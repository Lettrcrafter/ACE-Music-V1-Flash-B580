//! Same package source as audio.cpp's model manager. Read only the trusted
//! engine's specs. The GUI sends IDs, never repository names or local paths.
use acemusic::audio_install::{PIN, catalog_path};
use acemusic::fetch::{self, Hub, Progress, RemoteFile, Source};
use acemusic::settings::valid_audiocpp_id;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{OnceLock, atomic::AtomicBool};

// Resolve the common GGUF repository entirely offline. Never apply its
// checksums to packages that explicitly pinned another revision.
#[derive(serde::Deserialize)]
struct Index {
    repository: String,
    revision: String,
    files: BTreeMap<String, (u64, String)>,
}

fn indexed(
    repository: &str,
    revision: &str,
    files: &[(String, String)],
) -> Option<(&'static str, Vec<RemoteFile>)> {
    static INDEX: OnceLock<Index> = OnceLock::new();
    let index = INDEX.get_or_init(|| {
        serde_json::from_str(include_str!("../../../tools/audiocpp/gguf-index.json"))
            .expect("embedded GGUF index")
    });
    if repository != index.repository || !(revision == "main" || revision == index.revision) {
        return None;
    }
    let mut entries = Vec::new();
    for (remote, local) in files {
        let (size, digest) = index.files.get(remote)?;
        entries.push(RemoteFile {
            path: local.clone(),
            size: *size,
            sha256: (digest.len() == 64).then(|| digest.clone()),
            git_oid: (digest.len() == 40).then(|| digest.clone()),
        });
    }
    Some((&index.revision, entries))
}

struct Package {
    card: Value,
    repository: String,
    revision: String,
    download_revision: String,
    root: PathBuf,
    // Upstream path and its location after the package's strip_prefix.
    files: Vec<(String, String)>,
    indexed: Option<Vec<RemoteFile>>,
    recipe: Option<Value>,
}

pub struct Selection {
    id: &'static str,
    package: &'static Package,
    directory: PathBuf,
}

fn relative(name: &str) -> bool {
    !name.is_empty()
        && !name.contains([':', '\\'])
        && Path::new(name)
            .components()
            .all(|p| matches!(p, Component::Normal(_)))
        && name.split('/').all(|s| !matches!(s, "" | "." | ".."))
}

// Keep already downloaded, hash-pinned single-file recipes in their old locations.
fn pinned(id: &str) -> Option<&'static str> {
    match id {
        "ace_music_v1_flash_q4_0" => Some("flash-q4"),
        "ace_music_v1_flash_q8_0" => Some("flash-q8"),
        "ace_music_v1_flash_f16" => Some("flash-f16"),
        "supertonic_3_q8_0" => Some("supertonic"),
        "moss_soundeffect_q8_0" => Some("moss-sfx"),
        _ => None,
    }
}

fn tasks(spec: &Value, id: &str) -> Vec<&'static str> {
    // Upstream also tags talking portraits as SFX. Those produce video.
    if matches!(
        spec["family"].as_str(),
        Some("ditto" | "latentsync" | "liveavatar" | "soulx_flashhead" | "talkinghead")
    ) {
        return vec!["other"];
    }
    let mut kinds = Vec::new();
    for kind in ["music", "tts", "sfx"] {
        if spec["tasks"]
            .as_array()
            .is_some_and(|list| list.iter().any(|v| v == kind))
            && !(kind == "music" && id.contains("_small_sfx_")
                || kind == "sfx" && id.contains("_small_music_"))
        {
            kinds.push(kind);
        }
    }
    if kinds.is_empty() {
        kinds.push("other");
    }
    kinds
}

fn add_package(
    items: &mut BTreeMap<String, Package>,
    spec: &Value,
    p: &Value,
    backend: &str,
) -> Option<()> {
    let family = spec["family"].as_str()?;
    let id = p["id"].as_str()?;
    let target = p["target_directory"].as_str()?;
    let setting = |name: &str| {
        p["download"][name]
            .as_str()
            .or_else(|| spec["package_defaults"]["download"][name].as_str())
    };
    let repository = setting("repo")?;
    let revision = setting("revision")
        .filter(|r| !r.is_empty())
        .unwrap_or("main");
    if setting("kind")? != "huggingface_snapshot"
        || !valid_audiocpp_id(id)
        || !relative(target)
        || !relative(repository)
        || !relative(revision)
        || !repository
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b))
    {
        return None;
    }
    let prefix = p["strip_prefix"]
        .as_str()
        .unwrap_or("")
        .trim_end_matches('/');
    let prefix = if matches!(prefix, "." | "") {
        String::new()
    } else {
        format!("{prefix}/")
    };
    let mut files = Vec::new();
    for name in p["files"].as_array()? {
        let remote = name.as_str()?;
        let local = remote.strip_prefix(&prefix)?;
        if !relative(remote) || !relative(local) {
            return None;
        }
        files.push((remote.to_string(), local.to_string()));
    }
    if files.is_empty() {
        return None;
    }
    let metadata = indexed(repository, revision, &files);
    let revision = metadata.as_ref().map_or(revision, |(pinned, _)| *pinned);
    let size = metadata
        .as_ref()
        .map(|(_, entries)| entries.iter().map(|f| f.size).sum::<u64>());
    let root = Path::new("packages").join(target);
    let gguf: Vec<_> = files
        .iter()
        .filter(|(_, name)| name.ends_with(".gguf"))
        .collect();
    let entry = if family == "minimax_h3" {
        gguf.iter()
            .find(|(_, f)| f.starts_with("dit"))
            .map(|(_, f)| root.join(f))
    } else if gguf.len() == 1 {
        Some(root.join(&gguf[0].1))
    } else if p["format"] == "safetensors" {
        Some(root.clone())
    } else {
        None
    };
    // Pocket TTS needs a speaker at preparation time. Only offer the
    // embeddings that ship with this particular language and precision.
    let pocket = matches!(family, "pocket_tts" | "pocket_tts_small");
    let voices: Vec<_> = files
        .iter()
        .filter_map(|(_, file)| {
            let (folder, name) = file.rsplit_once('/')?;
            if Path::new(folder).file_name()? != "embeddings" {
                return None;
            }
            name.strip_suffix(".safetensors")
        })
        .collect();
    let required = spec["options"]["request"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|f| {
            f["required"] == true
                && !matches!(
                    f["name"].as_str(),
                    Some("lyrics" | "style" | "prompt" | "text" | "instruct")
                )
        });
    for kind in tasks(spec, id) {
        let key = pinned(id)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("cpp-{kind}-{id}"));
        if !valid_audiocpp_id(&key) {
            continue;
        }
        // Only create launch recipes for the text-to-audio interfaces. Other
        // packages remain downloadable, including auxiliary and video models.
        let direct = kind != "other"
            && (!pocket || !voices.is_empty())
            && !required
            && p["format"] != "rknn"
            && !matches!(
                family,
                "mulacover"
                    | "vevo2"
                    | "soulx_singer"
                    | "yingmusic_singer_plus"
                    | "index_tts2"
                    | "xtts_v2"
                    | "cosyvoice3"
                    | "sopro_tts"
                    | "echo_tts"
                    | "longcat_audiodit2"
            )
            && !(family == "qwen3_tts" && id.contains("_base_"));
        let device = if kind == "tts" && family != "minimax_h3" {
            "cpu"
        } else {
            backend
        };
        let mode = if spec["modes"]
            .as_array()
            .is_some_and(|m| m.iter().all(|v| v != "offline"))
        {
            "streaming"
        } else {
            "offline"
        };
        let recipe = entry.as_ref().filter(|_| direct).map(|path| {
            let mut recipe = json!({
                "family": family, "kind": kind, "mode": mode, "path": path, "backend": device
            });
            if pocket {
                recipe["voices"] = json!(voices);
            }
            recipe
        });
        let card = json!({"kind":kind,"family":family,"title":spec["display_name"],"status":spec["status"],
            "languages":spec["languages"],"package":id,"size":size,"label":p["display_name"],"format":p["format"],"backend":device,
            "repo":repository,"recommended":spec["ui"]["recommended_package"]==id || p["default"]==true,
            "download_only":recipe.is_none(),"gated":p["download"]["gated"].as_bool().unwrap_or(spec["package_defaults"]["download"]["gated"]==true)});
        items.insert(
            key,
            Package {
                card,
                repository: repository.to_string(),
                revision: revision.into(),
                download_revision: format!("{revision}/{}", prefix.trim_end_matches('/'))
                    .trim_end_matches('/')
                    .replace(' ', "%20"),
                root: root.clone(),
                files: files.clone(),
                indexed: metadata.as_ref().map(|(_, entries)| entries.clone()),
                recipe,
            },
        );
    }
    Some(())
}

fn load(manifest: &Path) -> Result<BTreeMap<String, Package>> {
    let build: Value = serde_json::from_slice(&fs::read(manifest)?)?;
    let backend = build["backend"]
        .as_str()
        .context("Missing audio.cpp backend")?;
    ensure!(
        build["revision"]
            .as_str()
            .is_some_and(|r| r.starts_with(PIN))
            && matches!(backend, "metal" | "cuda" | "hip" | "cpu" | "vulkan"),
        "Incompatible audio.cpp engine"
    );
    let mut items = BTreeMap::new();
    let specs = manifest.with_file_name("model_specs");
    for family in build["families"]
        .as_str()
        .unwrap_or_default()
        .split(',')
        .filter(|f| valid_audiocpp_id(f))
    {
        let path = specs.join(format!("{family}.json"));
        let Ok(bytes) = fs::read(path) else { continue };
        let Ok(spec) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        if spec["family"] != family {
            continue;
        }
        for p in spec["packages"].as_array().into_iter().flatten() {
            add_package(&mut items, &spec, p, backend);
        }
    }
    Ok(items)
}

fn catalog() -> &'static BTreeMap<String, Package> {
    static INDEX: OnceLock<BTreeMap<String, Package>> = OnceLock::new();
    INDEX.get_or_init(|| {
        catalog_path()
            .and_then(|path| load(&path).ok())
            .unwrap_or_default()
    })
}

pub fn extend(cards: &mut Value) {
    for (id, item) in catalog() {
        let mut card = item.card.clone();
        if !id.starts_with("cpp-") {
            if cards[id].is_null() {
                continue;
            }
            card["size"] = cards[id]["size"].clone();
            card["backend"] = cards[id]["backend"].clone();
        }
        cards[id] = card;
    }
}

pub fn select(root: &Path, ids: &[String]) -> Result<Vec<Selection>> {
    let mut seen = HashSet::new();
    ids.iter()
        .filter(|id| id.starts_with("cpp-"))
        .map(|id| {
            ensure!(seen.insert(id), "Duplicate audio.cpp selection");
            let (key, package) = catalog()
                .get_key_value(id)
                .context("Unknown audio.cpp package")?;
            Ok(Selection {
                id: key,
                package,
                directory: root.join("audio.cpp"),
            })
        })
        .collect()
}

pub fn installed(root: &Path) -> Vec<&'static str> {
    if !root.join("audio.cpp/packages").is_dir() {
        return vec![];
    }
    catalog()
        .iter()
        .filter(|(id, _)| id.starts_with("cpp-"))
        .filter_map(|(id, package)| {
            let model = Selection {
                id,
                package,
                directory: root.join("audio.cpp"),
            };
            (model.present() && model.configured().unwrap_or(false)).then_some(id.as_str())
        })
        .collect()
}

pub fn launchable(id: &str) -> bool {
    !id.starts_with("cpp-") || catalog().get(id).is_some_and(|p| p.recipe.is_some())
}

impl Selection {
    pub fn launchable(&self) -> bool {
        self.package.recipe.is_some()
    }

    fn path(&self) -> PathBuf {
        self.directory.join(format!("{}.json", self.id))
    }

    fn configured(&self) -> Result<bool> {
        let Some(recipe) = &self.package.recipe else {
            return Ok(true);
        };
        let path = self.path();
        ensure!(!path.is_symlink(), "Linked audio.cpp recipe");
        if !path.try_exists()? {
            return Ok(false);
        }
        ensure!(
            path.is_file()
                && path.metadata()?.len() <= 65536
                && serde_json::from_slice::<Value>(&fs::read(&path)?)? == *recipe,
            "Keeping custom recipe {}",
            path.display()
        );
        Ok(true)
    }

    fn present(&self) -> bool {
        let folder = self.directory.join(&self.package.root);
        if let Some(files) = &self.package.indexed {
            return files.iter().all(|file| {
                let path = folder.join(&file.path);
                !path.is_symlink()
                    && path
                        .metadata()
                        .is_ok_and(|m| m.is_file() && m.len() == file.size)
            });
        }
        self.package.files.iter().all(|(_, name)| {
            folder
                .join(name)
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0)
        })
    }

    fn plan(&self, token: Option<String>) -> Result<(Hub, Vec<RemoteFile>, PathBuf)> {
        let package = self.package;
        let folder = self.directory.join(&package.root);
        // Never follow a link out of the user's selected model folder.
        for (_, file) in &package.files {
            let path = folder.join(file);
            for dir in path
                .ancestors()
                .take_while(|dir| dir.starts_with(&self.directory))
            {
                ensure!(
                    !dir.is_symlink(),
                    "Linked audio.cpp package path: {}",
                    dir.display()
                );
            }
        }
        let mut hub = Hub::new(Source::HuggingFace, token);
        hub.repository = package.repository.clone();
        if let Some(files) = &package.indexed {
            hub.revision = &package.download_revision;
            return Ok((hub, files.clone(), folder));
        }
        hub.revision = &package.revision;
        let listing = hub.list()?;
        let mut files = Vec::new();
        for (remote, local) in &package.files {
            let mut file = listing
                .iter()
                .find(|f| f.path == *remote)
                .with_context(|| format!("Missing {remote} in {}", package.repository))?
                .clone();
            ensure!(
                file.sha256.is_some() || file.git_oid.is_some(),
                "Missing digest for {remote}"
            );
            file.path = local.clone();
            files.push(file);
        }
        hub.revision = &package.download_revision;
        Ok((hub, files, folder))
    }

    pub fn preview(&self) -> Result<(&'static str, Option<u64>, u64, bool)> {
        let configured = self.configured()?;
        if configured && self.present() {
            return Ok((self.id, Some(0), 0, false));
        }
        // Other repositories expose metadata only after authentication or
        // network access. Resolve those when the user actually starts.
        let Some(files) = &self.package.indexed else {
            return Ok((self.id, None, 0, true));
        };
        let folder = self.directory.join(&self.package.root);
        let total = files.iter().map(|file| file.size).sum();
        Ok((
            self.id,
            Some(total),
            fetch::preview_bytes(&folder, files),
            !configured,
        ))
    }

    pub fn install(
        &self,
        token: Option<String>,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(&Progress),
    ) -> Result<()> {
        let configured = self.configured()?;
        if configured && self.present() {
            return Ok(());
        }
        let (hub, files, folder) = self.plan(token)?;
        fetch::download(&hub, &files, &folder, cancel, progress)?;
        if !configured {
            let mut temp = tempfile::NamedTempFile::new_in(&self.directory)?;
            serde_json::to_writer_pretty(temp.as_file_mut(), &self.package.recipe)?;
            temp.persist_noclobber(self.path())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_keep_their_layout_and_only_audio_has_a_launch_recipe() {
        let spec = json!({"family":"stable_audio","tasks":["music","sfx"],
            "package_defaults":{"download":{"repo":"org/weights","kind":"huggingface_snapshot"}}});
        let mut p = json!({"id":"example","files":["folder/model.gguf","folder/extra/config.json"],
            "strip_prefix":"folder","target_directory":"audio","format":"gguf"});
        let mut items = BTreeMap::new();
        add_package(&mut items, &spec, &p, "metal").unwrap();
        assert_eq!(items.len(), 2);
        let effects = &items["cpp-sfx-example"];
        assert_eq!(effects.files[1].1, "extra/config.json");
        assert_eq!(effects.recipe.as_ref().unwrap()["kind"], "sfx");
        assert_eq!(effects.download_revision, "main/folder");
        p["id"] = json!("unsafe");
        p["target_directory"] = json!("../outside");
        assert!(add_package(&mut items, &spec, &p, "metal").is_none());
        assert_eq!(
            tasks(&json!({"family":"ditto","tasks":["sfx"]}), "portrait"),
            ["other"]
        );
    }

    #[test]
    fn kokoro_plan_uses_pinned_metadata_without_contacting_the_hub() {
        let files = vec![(
            "Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf".to_owned(),
            "kokoro-82m-q8_0.gguf".to_owned(),
        )];
        let (revision, entries) = indexed("audio-cpp/audio.cpp-gguf", "main", &files).unwrap();
        assert_eq!(revision.len(), 40);
        assert_eq!(entries[0].size, 189_550_976);
        assert_eq!(entries[0].sha256.as_deref().unwrap().len(), 64);
        assert_eq!(entries[0].path, files[0].1);
        assert!(indexed("other/repo", "main", &files).is_none());
        assert!(indexed("audio-cpp/audio.cpp-gguf", "another", &files).is_none());
    }

    #[test]
    fn pocket_tts_only_starts_with_the_speakers_in_its_package() {
        let spec = json!({"family":"pocket_tts","tasks":["tts"],
            "package_defaults":{"download":{"repo":"org/weights","kind":"huggingface_snapshot"}}});
        let mut p = json!({"id":"french","files":["model.gguf","embeddings/cosette.safetensors"],
            "target_directory":"French","format":"gguf"});
        let mut items = BTreeMap::new();
        add_package(&mut items, &spec, &p, "metal").unwrap();
        let item = &items["cpp-tts-french"];
        assert_eq!(item.recipe.as_ref().unwrap()["voices"], json!(["cosette"]));
        p["files"] = json!(["model.gguf"]);
        add_package(&mut items, &spec, &p, "metal").unwrap();
        assert!(items["cpp-tts-french"].recipe.is_none());
    }

    #[test]
    #[ignore = "requires a full engine and the local JSON output of audiocpp_model_manager list"]
    fn inventory_matches_native_manager() {
        let path = std::env::var_os("ACEMUSIC_TEST_INVENTORY").unwrap();
        let rows: Vec<Value> = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let expected: HashSet<_> = rows.iter().map(|r| r["id"].as_str().unwrap()).collect();
        let cards = crate::audio_models::cards();
        let actual: HashSet<_> = cards
            .as_object()
            .unwrap()
            .values()
            .map(|r| r["package"].as_str().unwrap())
            .collect();
        // Every visible package must have a destination for its license link.
        let guide = include_str!("../../../../docs/catalog/models.md");
        for card in cards.as_object().unwrap().values() {
            let family = card["family"].as_str().unwrap();
            let package = card["package"].as_str().unwrap();
            assert!(guide.contains(&format!("\n### {family}\n")), "{family}");
            assert!(guide.contains(&format!("| `{package}` |")), "{package}");
        }
        assert_eq!(actual.difference(&expected).count(), 0);
        assert_eq!(
            expected.difference(&actual).collect::<Vec<_>>(),
            Vec::<&&str>::new()
        );
        for row in rows {
            let item = catalog()
                .values()
                .find(|p| p.card["package"] == row["id"])
                .unwrap();
            let local: Vec<_> = item.files.iter().map(|(_, local)| local).collect();
            assert_eq!(row["package"]["files"], json!(local));
        }
        if let Some(output) = std::env::var_os("ACEMUSIC_TEST_CARDS") {
            fs::write(output, serde_json::to_vec(&cards).unwrap()).unwrap();
        }
    }

    #[test]
    #[ignore = "downloads a multi-file Pocket TTS package in a temporary test directory"]
    fn install_pocket() {
        let root = PathBuf::from(std::env::var_os("ACEMUSIC_TEST_AUDIO_ROOT").unwrap());
        let id = "cpp-tts-pocket_tts_english_q8_0";
        let model = select(&root, &[id.into()]).unwrap();
        let estimate = model[0].preview().unwrap();
        println!("Preview {estimate:?}");
        assert!(estimate.1.unwrap() < 500_000_000);
        model[0]
            .install(None, &AtomicBool::new(false), &mut |_| {})
            .unwrap();
        assert!(installed(&root).contains(&id));
        assert_eq!(model[0].preview().unwrap().2, 0);
    }
}
