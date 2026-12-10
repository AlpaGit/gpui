//! BUBBLE: cache des pipelines gardé sur le disque (`wgpu::PipelineCache`), d'un lancement à
//! l'autre.
//!
//! Vérifié dans wgpu `cddb2f5` (révision du fork) : seul Vulkan annonce
//! `Features::PIPELINE_CACHE` (`wgpu-hal/src/vulkan/adapter.rs`, un `VkPipelineCache`). En
//! Direct3D 12, `create_pipeline_cache` rend un cache vide qui ne garde rien
//! (`wgpu-hal/src/dx12/device.rs`) et la feature n'est pas annoncée ; OpenGL et Metal non plus,
//! et `wgpu::util::pipeline_cache_key` ne donne une clé que pour Vulkan. Sous Direct3D 12, le
//! gain d'un second lancement vient du cache des pilotes ; le lancement compte sur la
//! compilation à la demande (`lazy_pipelines`).
//!
//! Un fichier par carte (`wgpu_pipeline_cache_vulkan_<vendor>_<device>.bin`) dans le dossier de
//! cache de l'utilisateur, avec un en-tête à nous : la clé (version de ce format, API, carte,
//! pilote, shaders embarqués) et une somme de contrôle des données, que wgpu ne vérifie pas et
//! qui partent au pilote. Une clé qui ne correspond plus (pilote ou shaders changés) fait
//! repartir d'un cache vide, que le prochain enregistrement remplace : jamais d'ancien fichier
//! qui s'accumule.
//!
//! Plusieurs comptes démarrent ensemble : la lecture tolère un fichier absent, tronqué ou
//! corrompu (cache vide), et l'écriture passe par un fichier propre au processus renommé
//! ensuite. Un lecteur voit l'ancien fichier entier ou le nouveau, jamais un mélange ; le
//! dernier renommage gagne, et chaque version est complète.

use std::{
    io::Read,
    path::{Path, PathBuf},
};

use parking_lot::Mutex;

/// Version de l'en-tête et de la clé : la changer invalide les fichiers existants.
const FORMAT_VERSION: u32 = 1;
const MAGIC: [u8; 8] = *b"GPUIPLC1";
/// Signature, clé, longueur et somme de contrôle des données.
const HEADER_LEN: usize = 8 + 8 + 8 + 8;
/// Au-delà, le fichier n'est ni lu ni écrit. Les pipelines de GPUI en font moins d'un Mio.
const MAX_DATA: usize = 16 << 20;

/// FNV-1a sur 64 bits : stable d'une version de Rust à l'autre, contrairement au hacheur de
/// la bibliothèque standard, et sans dépendance. Pas cryptographique : il détecte une
/// troncature ou des octets abîmés, pas un fichier forgé (qui demanderait d'écrire dans le
/// dossier de l'utilisateur, d'où l'exécutable lui-même se remplace).
fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Clé d'un cache : tout ce qui rend ses données inutiles quand cela change.
pub(crate) fn cache_key(info: &wgpu::AdapterInfo, shaders: &[&str]) -> u64 {
    let mut hash = fnv1a(FNV_OFFSET, &FORMAT_VERSION.to_le_bytes());
    // Chaque champ précédé de sa longueur, pour que deux découpages ne se confondent pas.
    let mut field = |bytes: &[u8]| {
        hash = fnv1a(hash, &(bytes.len() as u64).to_le_bytes());
        hash = fnv1a(hash, bytes);
    };
    field(info.backend.to_str().as_bytes());
    field(&info.vendor.to_le_bytes());
    field(&info.device.to_le_bytes());
    field(info.driver.as_bytes());
    field(info.driver_info.as_bytes());
    for shader in shaders {
        field(shader.as_bytes());
    }
    hash
}

/// Contenu du fichier pour `data`.
fn encode(key: u64, data: &[u8]) -> Vec<u8> {
    // Une allocation par enregistrement, hors du fil de l'UI : le fichier s'écrit d'un bloc.
    let mut bytes = Vec::with_capacity(HEADER_LEN + data.len());
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&key.to_le_bytes());
    bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&fnv1a(FNV_OFFSET, data).to_le_bytes());
    bytes.extend_from_slice(data);
    bytes
}

/// Les données d'un fichier, si sa signature, sa clé, sa longueur et sa somme correspondent.
fn decode(bytes: &[u8], key: u64) -> Option<&[u8]> {
    let (header, data) = bytes.split_at_checked(HEADER_LEN)?;
    let word = |at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(header.get(at..at + 8)?.try_into().ok()?))
    };
    let stored_len = usize::try_from(word(16)?).ok()?;
    (header[..8] == MAGIC
        && word(8)? == key
        && stored_len == data.len()
        && word(24)? == fnv1a(FNV_OFFSET, data))
    .then_some(data)
}

/// Lit le fichier s'il existe et ne dépasse pas la taille permise.
fn read_capped(path: &Path) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if len > HEADER_LEN + MAX_DATA {
        return None;
    }
    // Lu en une fois, à la taille du fichier ; `take` borne un fichier qui grandirait pendant
    // la lecture.
    let mut bytes = Vec::with_capacity(len);
    file.take((HEADER_LEN + MAX_DATA) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    Some(bytes)
}

/// Écrit `bytes` dans `path` en passant par un fichier propre à ce processus, renommé ensuite :
/// un autre processus lit l'ancien contenu ou le nouveau, jamais une écriture en cours.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Le nom temporaire porte le PID : deux comptes n'écrivent jamais le même fichier.
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let written =
        std::fs::write(&temporary, bytes).and_then(|()| std::fs::rename(&temporary, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    written
}

/// Dossier de cache de l'utilisateur : `%LOCALAPPDATA%\Bubble\gpui-pipeline-cache` sous
/// Windows, `$XDG_CACHE_HOME/bubble/gpui-pipeline-cache` (ou `~/.cache/…`) ailleurs.
fn cache_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let base = std::env::var_os("LOCALAPPDATA")?;
        Some(Path::new(&base).join("Bubble").join("gpui-pipeline-cache"))
    }
    #[cfg(not(windows))]
    {
        let base = match std::env::var_os("XDG_CACHE_HOME") {
            Some(base) if !base.is_empty() => PathBuf::from(base),
            _ => Path::new(&std::env::var_os("HOME")?).join(".cache"),
        };
        Some(base.join("bubble").join("gpui-pipeline-cache"))
    }
}

/// Le cache d'un device et son fichier.
pub(crate) struct DiskPipelineCache {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    key: u64,
    /// Taille des données du fichier, lues ou écrites par ce processus (0 sans fichier
    /// valide). Le verrou range aussi les enregistrements du processus l'un après l'autre.
    stored: Mutex<usize>,
}

impl DiskPipelineCache {
    /// Le cache du device, rempli depuis le disque si possible. `None` si l'API n'en a pas
    /// (Direct3D 12, OpenGL, Metal) ou sans dossier de cache.
    pub(crate) fn open(
        device: &wgpu::Device,
        info: &wgpu::AdapterInfo,
        shaders: &[&str],
    ) -> Option<Self> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let name = wgpu::util::pipeline_cache_key(info)?;
        let path = cache_dir()?.join(format!("{name}.bin"));
        Some(Self::open_at(device, path, cache_key(info, shaders)))
    }

    fn open_at(device: &wgpu::Device, path: PathBuf, key: u64) -> Self {
        let bytes = read_capped(&path);
        let data = bytes.as_deref().and_then(|bytes| decode(bytes, key));
        if bytes.is_some() && data.is_none() {
            log::info!("GPU pipeline cache on disk ignored: other key or damaged");
        }
        // SAFETY: wgpu demande des données rendues par `PipelineCache::get_data`. Elles
        // viennent de ce fichier, que seul `save_if_grown` écrit avec ces données, et
        // n'arrivent ici qu'avec la même clé (même API, carte, pilote et shaders) et une somme
        // de contrôle juste. wgpu vérifie en plus son propre en-tête (carte, version du pilote,
        // taille) et, avec `fallback`, part d'un cache vide si les données ne lui conviennent
        // pas.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("gpui_pipeline_cache"),
                data,
                fallback: true,
            })
        };
        Self {
            cache,
            path,
            key,
            stored: Mutex::new(data.map_or(0, <[u8]>::len)),
        }
    }

    pub(crate) fn cache(&self) -> &wgpu::PipelineCache {
        &self.cache
    }

    /// Enregistre le cache s'il a grandi depuis le fichier lu ou écrit ; sinon rien, pour ne
    /// pas réécrire le même fichier à chaque fenêtre et à chaque lancement. Hors du fil de
    /// l'UI : appelé par le dernier fil de préchauffage.
    pub(crate) fn save_if_grown(&self) {
        let mut stored = self.stored.lock();
        let Some(data) = self.cache.get_data() else {
            return;
        };
        if data.len() <= *stored || data.len() > MAX_DATA {
            return;
        }
        match write_atomic(&self.path, &encode(self.key, &data)) {
            Ok(()) => {
                *stored = data.len();
                log::info!("GPU pipeline cache saved: {} KiB", data.len() / 1024);
            }
            // Un autre compte tient le fichier ou le disque est plein : le prochain lancement
            // réessaiera, rien n'est perdu.
            Err(error) => log::warn!("GPU pipeline cache not saved: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(driver_info: &str) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: "test".into(),
            vendor: 0x8086,
            device: 0x9a78,
            device_type: wgpu::DeviceType::IntegratedGpu,
            device_pci_bus_id: String::new(),
            driver: "Intel".into(),
            driver_info: driver_info.into(),
            backend: wgpu::Backend::Vulkan,
            subgroup_min_size: 0,
            subgroup_max_size: 0,
            transient_saves_memory: None,
            limit_bucket: None,
        }
    }

    /// La clé change avec le pilote et avec les shaders, et seulement avec eux.
    #[test]
    fn key_follows_driver_and_shaders() {
        let base = cache_key(&adapter("31.0.101.5186"), &["a", "b"]);
        assert_eq!(base, cache_key(&adapter("31.0.101.5186"), &["a", "b"]));
        assert_ne!(base, cache_key(&adapter("31.0.101.5333"), &["a", "b"]));
        assert_ne!(base, cache_key(&adapter("31.0.101.5186"), &["a", "c"]));
        // Les limites entre shaders comptent.
        assert_ne!(base, cache_key(&adapter("31.0.101.5186"), &["ab", ""]));
    }

    /// Un fichier relu rend ses données ; une autre clé, un fichier tronqué ou un octet abîmé
    /// ne rendent rien.
    #[test]
    fn decode_rejects_other_keys_and_damage() {
        let data = b"pipeline cache data";
        let bytes = encode(7, data);
        assert_eq!(decode(&bytes, 7), Some(&data[..]));
        assert_eq!(decode(&bytes, 8), None);
        for cut in [0, 1, HEADER_LEN - 1, HEADER_LEN, bytes.len() - 1] {
            assert_eq!(decode(&bytes[..cut], 7), None, "cut at {cut}");
        }
        let mut damaged = bytes.clone();
        damaged[HEADER_LEN + 3] ^= 0x40;
        assert_eq!(decode(&damaged, 7), None);
        let mut longer = bytes;
        longer.push(0);
        assert_eq!(decode(&longer, 7), None);
    }

    /// L'écriture remplace le fichier entier et ne laisse pas son fichier temporaire.
    #[test]
    fn write_atomic_replaces_the_file() -> std::io::Result<()> {
        let dir = std::env::temp_dir().join(format!("gpui-pipeline-cache-{}", std::process::id()));
        let path = dir.join("wgpu_pipeline_cache_vulkan_1_2.bin");
        write_atomic(&path, &encode(1, b"first, longer content"))?;
        write_atomic(&path, &encode(1, b"second"))?;
        let bytes = read_capped(&path);
        let leftovers = std::fs::read_dir(&dir)?.count();
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(
            bytes.as_deref().and_then(|bytes| decode(bytes, 1)),
            Some(&b"second"[..])
        );
        assert_eq!(leftovers, 1);
        Ok(())
    }

    /// Un fichier absent se lit comme aucun cache.
    #[test]
    fn a_missing_file_reads_as_none() {
        let path = std::env::temp_dir()
            .join("gpui-pipeline-cache-absent")
            .join("none.bin");
        assert!(read_capped(&path).is_none());
    }
}
