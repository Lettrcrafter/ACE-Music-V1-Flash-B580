//! Model downloads for the setup page: what this computer's configuration needs from the
//! hub, and one download at a time that the page follows and can stop.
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
    Ok(json!({
        "source": wanted.hub.source,
        "repository": wanted.hub.repository,
        "path": wanted.root,
        "folders": missing,
        "needs_install": wanted.extra.needs_install(&wanted.root),
        "bytes": wanted.extra.bytes() + wanted.files.iter().map(|file| file.size).sum::<u64>(),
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
