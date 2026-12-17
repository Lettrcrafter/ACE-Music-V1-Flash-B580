//! Fetch a single compressed executable. Paths, the digest and all model specs
//! come from the application, never from a model repository or the webview.
use acemusic::audio_install::{self, Asset, PIN, SERVER};
use acemusic::fetch::{self, Progress};
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use std::{
    fs,
    io::{self, Read, Seek, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

pub fn ready() -> bool {
    pending().is_ok_and(|asset| asset.is_none()) && audio_install::executable(PIN).is_file()
}

fn installed(asset: &Asset, directory: &Path) -> bool {
    let binary = directory.join(SERVER);
    !directory.is_symlink()
        && !binary.is_symlink()
        && directory.join("build.json").is_file()
        && directory.join("LICENSE.audio.cpp").is_file()
        && directory.join("NOTICES.audio.cpp").is_file()
        && directory.join("model_specs").is_dir()
        && asset.verify(&binary).is_ok()
}

pub fn pending() -> Result<Option<Asset>> {
    let Some(asset) = audio_install::asset()? else {
        return Ok(None);
    };
    let binary = audio_install::executable(PIN);
    if binary.parent().is_some_and(|path| installed(&asset, path)) {
        return Ok(None);
    }
    Ok(Some(asset))
}

fn source(asset: &Asset) -> Result<Box<dyn Read>> {
    let url = url::Url::parse(&asset.url)?;
    // Local trial builds can exercise the same installer before release.
    if url.scheme() == "file" {
        let path = url
            .to_file_path()
            .ok()
            .context("Invalid local engine location")?;
        return Ok(Box::new(
            fs::File::open(path).context("Local audio.cpp trial package is missing")?,
        ));
    }
    ensure!(url.scheme() == "https", "Expected HTTPS for audio.cpp");
    // A model hub credential must never be sent to the engine host.
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(Duration::from_secs(60)))
        .proxy(fetch::proxy())
        .build()
        .into();
    let response = agent
        .get(url.as_str())
        .header("Accept-Encoding", "identity")
        .call()?;
    ensure!(
        response.status().as_u16() == 200,
        "Incomplete audio.cpp download"
    );
    Ok(Box::new(response.into_body().into_reader()))
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err(fetch::Cancelled.into());
    }
    Ok(())
}

fn unpack(
    asset: &Asset,
    folder: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(&Progress),
) -> Result<()> {
    check_cancel(cancel)?;
    let mut state = Progress {
        file: format!("audio.cpp · {PIN}"),
        files: 1,
        bytes: asset.size,
        ..Default::default()
    };
    progress(&state);
    let mut reader = source(asset)?.take(asset.size + 1);
    let mut archive = tempfile::tempfile_in(folder)?;
    let mut buffer = vec![0u8; 128 * 1024];
    loop {
        check_cancel(cancel)?;
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        archive.write_all(&buffer[..n])?;
        state.bytes_done += n as u64;
        progress(&state);
    }
    ensure!(
        state.bytes_done == asset.size,
        "Incorrect audio.cpp download size"
    );
    state.checking = true;
    progress(&state);
    archive.rewind()?;
    let path = folder.join(SERVER);
    let mut output = fs::File::create_new(&path)?;
    let mut decoder = GzDecoder::new(archive).take(asset.binary_size + 1);
    io::copy(&mut decoder, &mut output)?;
    drop(output);
    check_cancel(cancel)?;
    asset.verify(&path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

pub fn install(
    asset: &Asset,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(&Progress),
) -> Result<()> {
    let manifest = audio_install::catalog_path().context("Missing audio.cpp catalog")?;
    stage(
        asset,
        &audio_install::directory(),
        manifest.parent().unwrap(),
        cancel,
        progress,
    )
}

fn stage(
    asset: &Asset,
    root: &Path,
    catalog: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(&Progress),
) -> Result<()> {
    check_cancel(cancel)?;
    let standard = root.join(PIN);
    let alternate = asset.alternate(root);
    if installed(asset, &alternate) || (!alternate.exists() && installed(asset, &standard)) {
        return Ok(());
    }
    // The default location also serves the standalone CLI. Leave any preexisting
    // custom build untouched, even if its upstream revision is identical.
    let destination = if standard.try_exists()? || alternate.try_exists()? {
        alternate
    } else {
        standard
    };
    let parent = destination.parent().context("Missing engine directory")?;
    fs::create_dir_all(parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".install-")
        .tempdir_in(parent)?;
    unpack(asset, stage.path(), cancel, progress)?;
    for name in ["build.json", "LICENSE.audio.cpp", "NOTICES.audio.cpp"] {
        fs::copy(catalog.join(name), stage.path().join(name))?;
    }
    let specs = stage.path().join("model_specs");
    fs::create_dir(&specs)?;
    for entry in fs::read_dir(catalog.join("model_specs"))? {
        check_cancel(cancel)?;
        let entry = entry?;
        if entry.file_type()?.is_file() && entry.path().extension().is_some_and(|ext| ext == "json")
        {
            fs::copy(entry.path(), specs.join(entry.file_name()))?;
        }
    }
    check_cancel(cancel)?;
    if installed(asset, &destination) {
        return Ok(());
    }
    // Only publish the engine after the last checksum and metadata copy.
    if destination.try_exists()? {
        ensure!(
            destination == asset.alternate(root) && !destination.is_symlink(),
            "Engine directory changed"
        );
        let backup = tempfile::tempdir_in(parent)?;
        let saved = backup.path().join("previous");
        fs::rename(&destination, &saved)?;
        if let Err(error) = fs::rename(stage.path(), &destination) {
            fs::rename(saved, &destination)?;
            return Err(error.into());
        }
    } else {
        fs::rename(stage.path(), &destination)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::GzEncoder};

    fn fixture(root: &Path) -> Asset {
        fs::create_dir(root.join("model_specs")).unwrap();
        for name in [
            "build.json",
            "LICENSE.audio.cpp",
            "NOTICES.audio.cpp",
            "model_specs/test.json",
        ] {
            fs::write(root.join(name), b"{}").unwrap();
        }
        let path = root.join("engine.gz");
        let mut gz = GzEncoder::new(fs::File::create(&path).unwrap(), Compression::fast());
        gz.write_all(b"abc").unwrap();
        gz.finish().unwrap();
        Asset {
            url: url::Url::from_file_path(&path).unwrap().to_string(),
            size: path.metadata().unwrap().len(),
            binary_size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into(),
        }
    }

    #[test]
    fn publish_verified_engine_once_and_reuse_without_source() {
        let tmp = tempfile::tempdir().unwrap();
        let catalog = tmp.path();
        let asset = fixture(catalog);
        let root = catalog.join("engines");
        let cancel = AtomicBool::new(false);
        stage(&asset, &root, catalog, &cancel, &mut |_| {}).unwrap();
        assert!(installed(&asset, &root.join(PIN)));
        for name in ["LICENSE.audio.cpp", "NOTICES.audio.cpp"] {
            assert_eq!(
                fs::read(root.join(PIN).join(name)).unwrap(),
                fs::read(catalog.join(name)).unwrap()
            );
        }
        assert!(root.join(PIN).join("model_specs/test.json").is_file());
        fs::rename(catalog.join("engine.gz"), catalog.join("offline")).unwrap();
        stage(&asset, &root, catalog, &cancel, &mut |_| {
            panic!("unexpected download")
        })
        .unwrap();
    }

    #[test]
    fn reject_bad_data_or_cancellation_before_publication() {
        let tmp = tempfile::tempdir().unwrap();
        let catalog = tmp.path();
        let mut asset = fixture(catalog);
        let root = catalog.join("engines");
        let cancel = AtomicBool::new(false);
        let error = stage(&asset, &root, catalog, &cancel, &mut |_| {
            cancel.store(true, Ordering::Relaxed);
        })
        .unwrap_err();
        assert!(error.is::<fetch::Cancelled>());
        cancel.store(false, Ordering::Relaxed);
        asset.sha256 = "0".repeat(64);
        let error = stage(&asset, &root, catalog, &cancel, &mut |_| {}).unwrap_err();
        assert!(error.to_string().contains("checksum"));
        asset.size += 1;
        assert!(stage(&asset, &root, catalog, &cancel, &mut |_| {}).is_err());
        asset.url = "http://example.org/unsafe".into();
        assert!(source(&asset).is_err());
        assert_eq!(fs::read_dir(root).unwrap().count(), 0);
    }

    #[test]
    fn existing_private_build_is_untouched() {
        let tmp = tempfile::tempdir().unwrap();
        let catalog = tmp.path();
        let asset = fixture(catalog);
        let root = catalog.join("engines");
        fs::create_dir_all(root.join(PIN)).unwrap();
        let original = root.join(PIN).join(SERVER);
        fs::write(&original, b"old").unwrap();
        stage(&asset, &root, catalog, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert!(installed(&asset, &asset.alternate(&root)));
        assert_eq!(fs::read(original).unwrap(), b"old");
    }
}
