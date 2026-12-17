//! Model downloads for the setup page: what this computer's configuration needs from the
//! hub, and one download at a time that the page follows and can stop.
use crate::audio_models as audio;

use acemusic::addons::{Addons, Step15};
use acemusic::fetch::{self, Hub, Progress, Source};
use acemusic::plan::{Precision, Runtime};
use anyhow::Result;
use serde::Serialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// What the page asks for: a folder (empty for the default one), the chosen precision,
/// a hub or "auto", and a token the user typed, which is used for this request and
/// never saved.
#[derive(Clone, serde::Deserialize)]
pub struct Request {
    pub path: String,
    pub precision: Option<String>,
    pub source: String,
    pub token: Option<String>,
    pub sheetsage2: bool,
    pub addons_only: bool,
    #[serde(default)]
    pub yue2: bool,
    #[serde(default)]
    pub audiocpp: Vec<String>,
    #[serde(default)]
    pub step10: bool,
    pub step_lm: Option<String>,
    pub step_dit: Option<String>,
    pub step_vae: Option<String>,
}

struct Wanted {
    hub: Hub,
    root: PathBuf,
    folders: Vec<&'static str>,
    files: Vec<fetch::RemoteFile>,
    extra: Addons,
    audio: Vec<audio::Model>,
    packages: Vec<crate::audio_catalog::Selection>,
    reuse_engine: bool,
}

fn wanted(request: &Request) -> Result<Wanted> {
    let step = match (&request.step_lm, &request.step_dit) {
        (Some(lm), Some(dit)) => Some(
            Step15::new(lm, &[dit])?.with_vae(
                request
                    .step_vae
                    .as_deref()
                    .unwrap_or(acemusic::addons::DEFAULT_VAE),
            )?,
        ),
        (None, None) => None,
        _ => anyhow::bail!("Select both an ACE-Step LM and DiT"),
    };
    let extra = Addons {
        step,
        yue2: request.yue2,
        step10: request.step10,
        sheetsage2: request.sheetsage2,
    };
    let token = request.token.clone().filter(|text| !text.trim().is_empty());
    let root = match request.path.trim() {
        "" => fetch::default_directory(),
        path => PathBuf::from(path),
    };
    let packages = crate::audio_catalog::select(&root, &request.audiocpp)?;
    let audio = audio::select(&root, &request.audiocpp)?;
    let reuse_engine = !request.audiocpp.is_empty()
        && audio::saved_engine(&acemusic::settings::read()).is_some_and(|(id, _)| {
            request
                .audiocpp
                .iter()
                .all(|model| *model == id || !crate::audio_catalog::launchable(model))
        });
    // Returning from Settings to add a component must not change a working
    // Flash installation or depend on the main model registry being online.
    if request.addons_only {
        let hf_token = if request.source == "modelscope" {
            None
        } else {
            token
        };
        return Ok(Wanted {
            hub: Hub::new(Source::HuggingFace, hf_token),
            root,
            folders: Vec::new(),
            files: Vec::new(),
            extra,
            audio,
            packages,
            reuse_engine,
        });
    }
    let hub = match Source::parse(&request.source) {
        Some(source) => Hub::new(source, token),
        // Hugging Face when it answers from here, else ModelScope.
        None => {
            let first = Hub::new(Source::HuggingFace, token.clone());
            if first.reachable() {
                first
            } else {
                Hub::new(Source::ModelScope, token)
            }
        }
    };
    let plan = acemusic::plan::recommend(&acemusic::hardware::detect());
    let runtime = plan.as_ref().map_or(Runtime::Vllm, |plan| plan.runtime);
    let precision = request
        .precision
        .as_deref()
        .and_then(Precision::parse)
        .or(plan.as_ref().map(|plan| plan.precision))
        .unwrap_or(Precision::Bf16);
    let remote = hub.list()?;
    let mut folders = fetch::folders(runtime, precision, &remote);
    fetch::include_installed(&mut folders, &remote, &root);
    let files = fetch::select(&remote, &folders);
    Ok(Wanted {
        hub,
        root,
        folders,
        files,
        extra,
        audio,
        packages,
        reuse_engine,
    })
}

/// A failure as the page shows it: `kind` picks the page's own words, `message` is the
/// detail under them.
pub fn failure(error: &anyhow::Error) -> Value {
    let (kind, endpoint) = if let Some(refused) = error.downcast_ref::<fetch::Refused>() {
        let kind = if refused.token {
            "forbidden"
        } else {
            "private"
        };
        (kind, Some(&refused.endpoint))
    } else if let Some(silent) = error.downcast_ref::<fetch::Unreachable>() {
        ("unreachable", Some(&silent.endpoint))
    } else {
        ("other", None)
    };
    // Which hub answered so: with "auto" the page does not know which one was asked.
    let source = endpoint.map(|endpoint| {
        if endpoint.contains("modelscope") {
            Source::ModelScope
        } else {
            Source::HuggingFace
        }
    });
    json!({"kind": kind, "source": source, "message": format!("{error:#}")})
}

impl Wanted {
    // Download-only tools do not need a generation engine. A mixed selection
    // shares one engine, even when its weights live in different repositories.
    fn engine(&self) -> Result<Option<acemusic::audio_install::Asset>> {
        if self.reuse_engine
            || (self.audio.is_empty() && !self.packages.iter().any(|p| p.launchable()))
        {
            return Ok(None);
        }
        crate::audio_engine::pending()
    }
}

/// What a download would fetch, without fetching it.
pub fn offer(request: &Request) -> Result<Value> {
    let wanted = wanted(request)?;
    let mut missing = Vec::new();
    let mut remaining = 0;
    for (folder, size) in wanted
        .folders
        .iter()
        .map(|&folder| {
            let files = fetch::select(&wanted.files, &[folder]);
            (folder, fetch::preview_bytes(&wanted.root, &files))
        })
        .chain(wanted.extra.preview_by_directory(&wanted.root))
    {
        if size > 0 {
            missing.push(folder);
            remaining += size;
        }
    }
    let mut audio_bytes = 0;
    let mut configure = false;
    if let Some(engine) = wanted.engine()? {
        missing.push("audio.cpp");
        audio_bytes += engine.size;
        remaining += engine.size;
    }
    let mut unknown_size = false;
    let previews = wanted
        .audio
        .iter()
        .map(|model| {
            model
                .preview()
                .map(|(id, total, left, pending)| (id, Some(total), left, pending))
        })
        .chain(
            wanted
                .packages
                .iter()
                .map(crate::audio_catalog::Selection::preview),
        );
    for preview in previews {
        let (id, total, left, pending) = preview?;
        if left > 0 || total.is_none() {
            missing.push(id);
        }
        unknown_size |= total.is_none();
        remaining += left;
        audio_bytes += total.unwrap_or_default();
        configure |= pending;
    }
    Ok(json!({
        "source": wanted.hub.source,
        "repository": wanted.hub.repository,
        "path": wanted.root,
        "folders": missing,
        "unknown_size": unknown_size,
        "needs_install": configure || wanted.extra.needs_install(&wanted.root),
        "bytes": audio_bytes + wanted.extra.bytes() + wanted.files.iter().map(|file| file.size).sum::<u64>(),
        "remaining_bytes": remaining,
    }))
}

#[derive(Clone, Default, Serialize)]
pub struct Status {
    pub running: bool,
    /// The last download finished and its files are in `path`.
    pub done: bool,
    pub stopped: bool,
    pub error: Option<Value>,
    pub path: Option<PathBuf>,
    pub progress: Progress,
    pub installing: Option<String>,
}

#[derive(Default)]
pub struct Downloads {
    pub status: Mutex<Status>,
    cancel: AtomicBool,
}

impl Downloads {
    /// Start a download unless one is running.
    pub fn start(self: &Arc<Self>, request: Request) {
        {
            let mut status = self.status.lock().unwrap();
            if status.running {
                return;
            }
            *status = Status {
                running: true,
                ..Status::default()
            };
        }
        self.cancel.store(false, Ordering::Relaxed);
        let downloads = self.clone();
        std::thread::spawn(move || {
            let result = wanted(&request).and_then(|wanted| {
                downloads.status.lock().unwrap().path = Some(wanted.root.clone());
                let mut progress =
                    |state: &Progress| downloads.status.lock().unwrap().progress = state.clone();
                if let Some(engine) = wanted.engine()? {
                    crate::audio_engine::install(&engine, &downloads.cancel, &mut progress)?;
                }
                if !wanted.files.is_empty() {
                    fetch::download(
                        &wanted.hub,
                        &wanted.files,
                        &wanted.root,
                        &downloads.cancel,
                        &mut progress,
                    )?;
                }
                // A token entered for ModelScope is never sent to Hugging Face.
                let token = if wanted.hub.source == Source::HuggingFace {
                    wanted.hub.token
                } else {
                    None
                };
                for model in &wanted.audio {
                    model.install(token.clone(), &downloads.cancel, &mut progress)?;
                }
                for package in &wanted.packages {
                    package.install(token.clone(), &downloads.cancel, &mut progress)?;
                }
                wanted.extra.setup(
                    &wanted.root,
                    token,
                    &downloads.cancel,
                    &mut progress,
                    |line| {
                        downloads.status.lock().unwrap().installing = Some(line.to_owned());
                    },
                )
            });
            let mut status = downloads.status.lock().unwrap();
            status.running = false;
            match result {
                Ok(()) => status.done = true,
                Err(error) if error.is::<fetch::Cancelled>() => status.stopped = true,
                Err(error) => status.error = Some(failure(&error)),
            }
        });
    }

    /// Ask the running download to stop; what arrived is kept for the next one.
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Run the test binary under Contents/MacOS with a disposable HOME and
    // the built app's Resources. No model weights or live service required.
    #[test]
    #[ignore = "requires a thin macOS bundle and an empty temporary HOME"]
    fn thin_bundle_installs_only_for_generation() {
        let home = PathBuf::from(std::env::var_os("ACEMUSIC_TRIAL_ROOT").unwrap());
        assert_eq!(std::env::var_os("HOME").unwrap(), home.as_os_str());
        let engine_root = acemusic::audio_install::directory();
        assert!(!engine_root.exists());
        let mut request: Request = serde_json::from_value(json!({
            "path": home.join("models"), "source":"huggingface",
            "sheetsage2":false, "addons_only":true,
        }))
        .unwrap();
        let catalog = audio::cards();
        let cards = catalog.as_object().unwrap();
        assert!(cards.contains_key("supertonic"));
        let asset = crate::audio_engine::pending().unwrap().unwrap();
        assert!(wanted(&request).unwrap().engine().unwrap().is_none());
        let other = cards.iter().find(|(_, c)| c["kind"] == "other").unwrap().0;
        request.audiocpp = vec![other.clone()];
        assert!(wanted(&request).unwrap().engine().unwrap().is_none());
        request.audiocpp = vec!["supertonic".into(), "moss-sfx".into()];
        let plan = offer(&request).unwrap();
        assert_eq!(
            plan["folders"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|s| **s == "audio.cpp")
                .count(),
            1
        );
        assert!(!engine_root.exists());
        crate::audio_engine::install(&asset, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert!(crate::audio_engine::ready());
        let second = offer(&request).unwrap();
        assert_eq!(
            plan["remaining_bytes"].as_u64().unwrap() - second["remaining_bytes"].as_u64().unwrap(),
            asset.size
        );
        assert!(crate::audio_engine::pending().unwrap().is_none());
    }

    #[test]
    #[ignore = "requires the packaged catalog, a temporary HOME and a real Kokoro download"]
    fn setup_downloads_kokoro_from_a_clean_install() {
        let home = PathBuf::from(std::env::var_os("ACEMUSIC_TRIAL_ROOT").unwrap());
        assert_eq!(std::env::var_os("HOME").unwrap(), home.as_os_str());
        let id = "cpp-tts-kokoro_82m_q8_0";
        let request: Request = serde_json::from_value(json!({
            "path": home.join("models"), "source":"auto", "audiocpp":[id],
            "sheetsage2":false, "addons_only":true,
        }))
        .unwrap();
        let start = std::time::Instant::now();
        let plan = offer(&request).unwrap();
        eprintln!("Offer in {:?}: {plan}", start.elapsed());
        assert!(
            plan["folders"]
                .as_array()
                .unwrap()
                .iter()
                .any(|name| name == id)
        );
        let downloads = Arc::new(Downloads::default());
        downloads.start(request.clone());
        loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            let status = downloads.status.lock().unwrap().clone();
            if !status.running {
                assert!(status.done, "{:?}", status.error);
                break;
            }
            if start.elapsed().as_secs() > 300 {
                downloads.stop();
                panic!("Download timed out at {:?}", status.progress);
            }
        }
        assert!(crate::audio_engine::ready());
        assert!(audio::installed(&home.join("models")).contains(&id));
        assert_eq!(offer(&request).unwrap()["remaining_bytes"], 0);
        eprintln!("Installed and ready in {:?}", start.elapsed());
    }

    #[test]
    fn returning_to_setup_can_install_both_addons_without_listing_flash() {
        let root = tempfile::tempdir().unwrap();
        let mut request = Request {
            path: root.path().to_string_lossy().into_owned(),
            precision: None,
            source: "huggingface".into(),
            token: None,
            sheetsage2: true,
            addons_only: true,
            yue2: true,
            audiocpp: vec![],
            step10: false,
            step_lm: None,
            step_dit: None,
            step_vae: None,
        };
        let plan = offer(&request).unwrap();
        assert_eq!(
            plan["folders"],
            json!([
                "yue2",
                "yue2/vae",
                "sheetsage2/SheetSage2",
                "sheetsage2/MERT-v2-FullSong"
            ])
        );
        assert_eq!(plan["remaining_bytes"], plan["bytes"]);
        assert_eq!(plan["needs_install"], true);
        assert_eq!(root.path().read_dir().unwrap().count(), 0);
        request.step_lm = Some("4B".into());
        request.step_dit = Some("xl-sft".into());
        let combined = offer(&request).unwrap();
        assert_eq!(
            combined["bytes"].as_u64().unwrap(),
            plan["bytes"].as_u64().unwrap() + 19_947_675_968
        );
        request.yue2 = false;
        request.sheetsage2 = false;
        let only_step = offer(&request).unwrap();
        assert_eq!(only_step["remaining_bytes"], 19_947_675_968_u64);
        assert_eq!(only_step["needs_install"], true);
        assert!(
            !only_step["folders"]
                .as_array()
                .unwrap()
                .contains(&json!("step15/scragvae"))
        );
        request.step_vae = Some("scragvae".into());
        let community = offer(&request).unwrap();
        assert_eq!(community["remaining_bytes"], 20_285_066_436_u64);
        assert!(
            community["folders"]
                .as_array()
                .unwrap()
                .contains(&json!("step15/scragvae"))
        );
        request.step_vae = None;
        request.step_dit = None;
        assert!(offer(&request).is_err());
        request.step_lm = None;
        request.yue2 = true;
        let native = offer(&request).unwrap();
        assert_eq!(native["folders"], json!(["yue2", "yue2/vae"]));
        request.yue2 = false;
        request.step10 = true;
        let legacy = offer(&request).unwrap();
        assert_eq!(legacy["folders"], json!(["step10"]));
        assert_eq!(legacy["bytes"], 8_275_790_207_u64);
        request.step10 = false;
        request.sheetsage2 = true;
        assert_eq!(
            offer(&request).unwrap()["folders"],
            json!(["sheetsage2/SheetSage2", "sheetsage2/MERT-v2-FullSong"])
        );
    }
}
