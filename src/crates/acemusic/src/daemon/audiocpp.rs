//! Only execute installed builds from the user's private engine directory.
//! A model recipe, API request or settings file cannot provide an executable path.
use acemusic::settings::valid_audiocpp_id;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

pub use acemusic::audio_install::PIN;
use acemusic::audio_install::{directory, executable, manifest_path};

struct Recipe {
    family: String,
    kind: String,
    backend: String,
}

// Only inspect small local manifests. Discovery must never start model processes.
fn manifest(path: &Path) -> Option<Value> {
    let meta = path.metadata().ok()?;
    if !meta.is_file() || meta.len() > 65536 {
        return None;
    }
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn recipe(path: &Path) -> Option<(String, Recipe)> {
    if path.extension()? != "json" {
        return None;
    }
    let id = path.file_stem()?.to_str()?;
    let data = manifest(path)?;
    let family = data["family"].as_str()?;
    let kind = data["kind"].as_str().unwrap_or("music");
    let backend = data["backend"].as_str()?;
    let weights = data["path"].as_str()?;
    if !valid_audiocpp_id(id)
        || family.is_empty()
        || family.len() > 80
        || !family
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        || !matches!(kind, "music" | "tts" | "sfx")
        || !matches!(backend, "cpu" | "metal" | "cuda" | "hip" | "vulkan")
        || weights.is_empty()
    {
        return None;
    }
    let file = path.parent()?.join(weights);
    if !(file.is_dir() || file.extension().is_some_and(|e| e == "gguf") && file.is_file()) {
        return None;
    }
    Some((
        id.to_owned(),
        Recipe {
            family: family.into(),
            kind: kind.into(),
            backend: backend.into(),
        },
    ))
}

fn compatible(build: Option<&Value>, recipe: &Recipe) -> bool {
    // External builds report capabilities when the private server starts.
    let Some(build) = build else { return true };
    (recipe.backend == "cpu" || build["backend"] == recipe.backend)
        && build["families"]
            .as_str()
            .is_some_and(|names| names.split(',').any(|s| s == recipe.family))
}

fn versions() -> Vec<String> {
    if env::var_os("ACEMUSIC_AUDIOCPP_SERVER").is_some() {
        return vec!["external".into()];
    }
    let mut builds = Vec::new();
    if let Ok(files) = fs::read_dir(directory()) {
        for entry in files.flatten() {
            if let Some(id) = entry.file_name().to_str()
                && id != "external"
                && valid_audiocpp_id(id)
                && executable(id).is_file()
            {
                builds.push(id.to_owned());
            }
        }
    }
    if !builds.iter().any(|id| id == PIN) && executable(PIN).is_file() {
        builds.push(PIN.to_owned());
    }
    builds.sort_by_key(|v| (v != PIN, v.clone()));
    builds
}

pub fn inventory(value: &mut Value, models: &Path) {
    let builds = versions();
    let recipes: BTreeMap<_, _> = fs::read_dir(models.join("audio.cpp"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| recipe(&entry.path()))
        .collect();
    if builds.is_empty() && recipes.is_empty() {
        return;
    }
    let mut supported = BTreeMap::new();
    for id in &builds {
        let build = if id == "external" {
            None
        } else {
            manifest(&manifest_path(id))
        };
        let names: Vec<_> = recipes
            .iter()
            .filter(|(_, r)| compatible(build.as_ref(), r))
            .map(|(id, _)| id)
            .collect();
        supported.insert(id, names);
    }
    let kinds: BTreeMap<_, _> = recipes.iter().map(|(id, r)| (id, &r.kind)).collect();
    value["audiocpp"] =
        json!({"versions":builds, "models":kinds, "supported":supported, "recommended":PIN});
}

pub fn resolve(models: &Path, id: &str, version: &str) -> Result<(String, String, String)> {
    if !valid_audiocpp_id(id) {
        bail!("Invalid audio.cpp model ID");
    }
    let (_, selected) = recipe(&models.join("audio.cpp").join(format!("{id}.json")))
        .context("Choose an installed audio.cpp model in MODELS/audio.cpp")?;
    let (version, path) = if let Some(path) = env::var_os("ACEMUSIC_AUDIOCPP_SERVER") {
        ("external", PathBuf::from(path))
    } else {
        if !valid_audiocpp_id(version) || version == "external" {
            bail!("Invalid audio.cpp build ID");
        }
        let build = manifest(&manifest_path(version));
        if !compatible(build.as_ref(), &selected) {
            bail!("Choose a build with support for this audio.cpp model and device");
        }
        let server = executable(version);
        if version == PIN
            && let Some(asset) = acemusic::audio_install::asset()?
        {
            asset
                .verify(&server)
                .context("Install the pinned audio.cpp engine in Setup")?;
        }
        (version, server)
    };
    if !path.is_absolute() || !path.is_file() {
        bail!(
            "Missing audio.cpp server. Install build {version} or select another installed build"
        );
    }
    Ok((
        id.into(),
        version.into(),
        path.to_str().context("Invalid audio.cpp path")?.into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_skips_missing_weights_and_unrelated_files() {
        let root = env::temp_dir().join(format!("ace-audiocpp-{}", super::super::new_id()));
        let folder = root.join("audio.cpp");
        fs::create_dir_all(&folder).unwrap();
        let cfg = json!({"path":"voice.gguf","family":"supertonic","backend":"cpu","kind":"tts"});
        for name in ["speech.json", "bad.name.json", "speech.ini"] {
            fs::write(folder.join(name), cfg.to_string()).unwrap();
        }
        assert!(recipe(&folder.join("speech.json")).is_none());
        fs::write(folder.join("voice.gguf"), []).unwrap();
        let mut found = json!({});
        inventory(&mut found, &root);
        assert_eq!(found["audiocpp"]["models"], json!({"speech":"tts"}));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn inventory_filters_by_compiled_families_and_device() {
        let build = json!({"backend":"cuda","families":"ace_music,supertonic"});
        let mut selected = Recipe {
            family: "supertonic".into(),
            kind: "tts".into(),
            backend: "cpu".into(),
        };
        assert!(compatible(Some(&build), &selected));
        selected.backend = "metal".into();
        assert!(!compatible(Some(&build), &selected));
        selected.backend = "cuda".into();
        selected.family = "moss_soundeffect".into();
        assert!(!compatible(Some(&build), &selected));
    }

    #[test]
    fn checked_launch_rejects_paths_and_native_overrides_win() {
        use acemusic::{runtime::uses_audiocpp, settings::checked_launch};
        let mut launch =
            json!({"mode":"auto","model":"audiocpp","audiocpp":"speech","audiocpp_version":PIN});
        assert_eq!(checked_launch(&launch).unwrap(), launch);
        assert!(uses_audiocpp(&json!({}), &launch));
        assert!(!uses_audiocpp(&json!({"model":"flash"}), &launch));
        assert!(!uses_audiocpp(&json!({"backend":"cpp"}), &launch));
        for name in ["", "dir/model", "..", "../bin", "an id"] {
            launch["audiocpp_version"] = json!(name);
            assert!(checked_launch(&launch).is_err());
            assert!(resolve(Path::new("."), name, PIN).is_err());
        }
    }
}
