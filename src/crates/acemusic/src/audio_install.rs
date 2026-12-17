//! The pinned catalog can ship independently of the native engine. Only the
//! signed app and the private install directory supply executable locations.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

pub const PIN: &str = "97ec89001d49";
pub const SERVER: &str = if cfg!(windows) {
    "audiocpp_server.exe"
} else {
    "audiocpp_server"
};

pub fn directory() -> PathBuf {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".local/share/acemusic/audiocpp")
}

fn resources() -> Option<PathBuf> {
    let exe = env::current_exe().ok()?;
    let parent = exe.parent()?;
    if cfg!(target_os = "macos") && parent.ends_with("Contents/MacOS") {
        return Some(parent.join("../Resources/audiocpp"));
    }
    if cfg!(windows) {
        return Some(parent.join("audiocpp"));
    }
    // Tauri stages resources by product name under usr/lib, also inside AppImages.
    if cfg!(target_os = "linux") && parent.ends_with("usr/bin") {
        return Some(parent.join("../lib/ACE Music/audiocpp"));
    }
    None
}

#[derive(serde::Deserialize, Debug)]
pub struct Asset {
    pub url: String,
    pub size: u64,
    pub binary_size: u64,
    pub sha256: String,
}

impl Asset {
    pub fn read(path: &Path) -> Result<Self> {
        let asset: Self = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            asset.sha256.len() == 64
                && asset.sha256.bytes().all(|c| c.is_ascii_hexdigit())
                && (1..=512 * 1024 * 1024).contains(&asset.size)
                && (1..=1024 * 1024 * 1024).contains(&asset.binary_size),
            "Invalid audio.cpp engine manifest"
        );
        Ok(asset)
    }

    // Keep earlier custom or partial builds intact, even at the same revision.
    pub fn alternate(&self, root: &Path) -> PathBuf {
        root.join(".managed").join(PIN).join(&self.sha256)
    }

    pub fn verify(&self, binary: &Path) -> Result<()> {
        let mut input = fs::File::open(binary)?;
        ensure!(
            input.metadata()?.len() == self.binary_size,
            "Wrong audio.cpp engine size"
        );
        let mut hash = Sha256::new();
        io::copy(&mut input, &mut hash)?;
        ensure!(
            format!("{:x}", hash.finalize()) == self.sha256,
            "audio.cpp engine checksum mismatch"
        );
        Ok(())
    }
}

pub fn asset() -> Result<Option<Asset>> {
    let Some(folder) = resources() else {
        return Ok(None);
    };
    let path = folder.join("download.json");
    if !path.try_exists()? {
        return Ok(None);
    }
    let mut asset = Asset::read(&path)?;
    if asset.url == "bundled:engine.gz" {
        asset.url = url::Url::from_file_path(folder.join("engine.gz"))
            .map_err(|_| anyhow::anyhow!("Invalid bundled engine path"))?
            .to_string();
    }
    Ok(Some(asset))
}

pub fn executable(version: &str) -> PathBuf {
    let root = directory();
    if version == PIN {
        if let Ok(Some(asset)) = asset() {
            let alternate = asset.alternate(&root).join(SERVER);
            if alternate.is_file() {
                return alternate;
            }
        } else if let Ok(exe) = env::current_exe()
            && exe
                .parent()
                .is_some_and(|dir| dir.ends_with("Contents/MacOS"))
            && exe.with_file_name(SERVER).is_file()
        {
            return exe.with_file_name(SERVER);
        }
    }
    root.join(version).join(SERVER)
}

pub fn manifest_path(version: &str) -> PathBuf {
    let server = executable(version);
    if let Some(parent) = server.parent()
        && parent.ends_with("Contents/MacOS")
    {
        return parent.join("../Resources/audiocpp/build.json");
    }
    server.with_file_name("build.json")
}

/// Setup must work before any executable has been installed.
pub fn catalog_path() -> Option<PathBuf> {
    if let Some(folder) = resources()
        && folder.join("download.json").is_file()
    {
        return Some(folder.join("build.json"));
    }
    executable(PIN).is_file().then(|| manifest_path(PIN))
}
