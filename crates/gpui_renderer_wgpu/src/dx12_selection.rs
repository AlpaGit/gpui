//! BUBBLE: les cartes Direct3D 12 de la sélection, lues dans DXGI sans ouvrir de device.
//!
//! `enumerate_adapters` de wgpu-hal crée un `ID3D12Device` sur chaque adaptateur pour lire ses
//! capacités (WARP compris), et la sélection lâchait ensuite ceux qu'elle ne gardait pas sur un
//! fil détaché, pendant que la fenêtre s'ouvrait sur la carte retenue. Mesuré au débogueur sur
//! une RTX 4070 Ti SUPER seule : deux `D3D12CreateDevice` au lancement, un `~CDevice` (WARP) sur
//! `gpu-adapter-release` entre les deux swapchains de la fenêtre ; trois devices ouverts sur le
//! hybrid laptop (RTX 4070 Laptop + integrated Radeon + WARP) where probing all adapters crashed
//! en ouvrant le sien. Ici, DXGI donne la liste (nom, identifiants, LUID, drapeau logiciel), et
//! la sélection n'ouvre que la carte qu'elle essaie (`wgpu_hal::dx12::Instance::expose_adapter`).
//!
//! Limites connues, vues sur entrées synthétiques seulement (revue du 30/11/2026), sans
//! événement réel qui les produise ; à corriger quand un poste les montre :
//! - deux cartes de LUID différents et de même description (modèle, révision, mémoire, nom) ne
//!   comptent que pour une ([`Candidate::same_card`]) : si la première est refusée, la seconde
//!   n'est pas essayée en Direct3D 12 ;
//! - sans `IDXGIFactory6` (Windows 10 avant 1803), l'ordre est celui d'`EnumAdapters1`, qui
//!   commence par la carte du bureau principal : l'intégrée d'un portable hybride peut passer
//!   avant la discrète quand `ZED_DEVICE_ID` ne désigne rien.

/// Seuil de mémoire vidéo dédiée distinguant un GPU dédié d'un GPU intégré (485-512 Mio sur
/// Ryzen/Intel) in DXGI without opening an `ID3D12Device`.
const DISCRETE_VRAM_THRESHOLD: usize = 1 << 30;

/// Règle déterminant les adaptateurs préférés d'une passe Direct3D 12 sans créer de device :
/// - si `ZED_DEVICE_ID` est renseigné (non nul), seule cette carte est préférée (même si elle
///   manque à cette passe, afin de ne jamais rabattre un filtre discret vers un iGPU avant les
///   passes secondaires) ;
/// - sinon, si la liste mêle une carte dédiée (`>= 1 Gio`) et une carte beaucoup plus petite
///   (iGPU `< max(1 Gio, max_vram / 2)`), seules les cartes dédiées sont préférées ;
/// - sinon, si une passe précédente a déjà constaté une carte dédiée (`discrete_known`) mais que
///   cette passe ne voit qu'un iGPU (`< 1 Gio`), l'iGPU reste reporté aux passes secondaires ;
/// - sinon (iGPU seul ou cartes homogènes), toute carte matérielle est préférée.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PreferredRule {
    ByDeviceId(u32),
    DedicatedMin(usize),
    AllHardware,
}

impl PreferredRule {
    /// Calcule la règle et indique si un GPU dédié (`>= 1 Gio`) a été observé dans cette passe.
    pub(crate) fn from_candidates(
        candidates: &[Candidate],
        device_id_filter: Option<u32>,
        discrete_known: bool,
    ) -> (Self, bool) {
        let mut max_vram = 0_usize;
        let mut min_vram = usize::MAX;
        let mut hardware_count = 0_usize;
        for candidate in candidates {
            if candidate.software {
                continue;
            }
            hardware_count += 1;
            max_vram = max_vram.max(candidate.dedicated_memory);
            min_vram = min_vram.min(candidate.dedicated_memory);
        }
        let saw_discrete = max_vram >= DISCRETE_VRAM_THRESHOLD;
        if let Some(id) = device_id_filter
            && id != 0
        {
            return (Self::ByDeviceId(id), saw_discrete);
        }
        if hardware_count >= 2 && saw_discrete {
            let cutoff = DISCRETE_VRAM_THRESHOLD.max(max_vram / 2);
            if min_vram < cutoff {
                return (Self::DedicatedMin(cutoff), true);
            }
        }
        if discrete_known && hardware_count > 0 && !saw_discrete {
            return (Self::DedicatedMin(DISCRETE_VRAM_THRESHOLD), false);
        }
        (Self::AllHardware, saw_discrete)
    }

    pub(crate) const fn matches(self, candidate: &Candidate) -> bool {
        if candidate.software {
            return false;
        }
        match self {
            Self::ByDeviceId(id) => candidate.device != 0 && candidate.device == id,
            Self::DedicatedMin(cutoff) => candidate.dedicated_memory >= cutoff,
            Self::AllHardware => true,
        }
    }
}

/// Une carte que DXGI rend, sans device.
#[derive(Debug)]
pub(crate) struct Candidate {
    /// `AdapterLuid` DXGI, poids fort en haut.
    pub(crate) luid: u64,
    /// Le nom DXGI : une `String` par carte et par sélection, pour le journal.
    pub(crate) name: String,
    pub(crate) vendor: u32,
    pub(crate) device: u32,
    pub(crate) subsystem: u32,
    pub(crate) revision: u32,
    pub(crate) dedicated_memory: usize,
    /// `DXGI_ADAPTER_FLAG_SOFTWARE` (WARP), ou un nom de rendu logiciel connu.
    pub(crate) software: bool,
}

impl Candidate {
    /// Même carte : même LUID, ou une seconde entrée DXGI de la même carte sous un autre LUID
    /// (e.g. RTX 4070 SUPER reported under two LUIDs `14efc` and `23f2f`). Two identical physical GPUs
    /// passent aussi pour une seule, faute d'autre signe chez DXGI : la première reste.
    fn same_card(&self, other: &Self) -> bool {
        self.luid == other.luid
            || (self.vendor == other.vendor
                && self.device == other.device
                && self.subsystem == other.subsystem
                && self.revision == other.revision
                && self.dedicated_memory == other.dedicated_memory
                && self.name == other.name)
    }
}

/// À l'entrée, `software` est le drapeau brut de DXGI. Le nom complète ensuite le classement.
fn push_distinct(candidates: &mut Vec<Candidate>, mut candidate: Candidate) {
    // Sans GPU matériel, DXGI peut aussi présenter WARP comme un GPU intégré.
    // Comme wgpu-hal (dxgi::factory::should_keep_adapter), écarter cet alias avant
    // le dédoublonnage, sinon son LUID introuvable masque celui du vrai WARP.
    if candidate.vendor == 0x1414
        && !candidate.software
        && candidate.name.contains("Microsoft Basic Render Driver")
    {
        return;
    }
    if let Some(first) = candidates.iter().find(|known| known.same_card(&candidate)) {
        log::info!(
            "Skipping DXGI twin adapter: {} (luid={:x}, same card as luid={:x})",
            candidate.name,
            candidate.luid,
            first.luid,
        );
        return;
    }
    candidate.software = candidate.software || crate::is_software_adapter_name(&candidate.name);
    candidates.push(candidate);
}

/// L'ordre des essais : la carte de `ZED_DEVICE_ID` (carte discrète retenue au lancement
/// d'avant), puis le matériel dans l'ordre de DXGI (haute performance d'abord : la carte
/// discrète d'un portable hybride), puis le rendu logiciel. Tri stable.
#[cfg(any(target_os = "windows", test))]
pub(crate) fn order(candidates: &mut [Candidate], device_id_filter: Option<u32>) {
    candidates.sort_by_key(|candidate| {
        let chosen =
            device_id_filter.is_some_and(|id| candidate.device != 0 && candidate.device == id);
        (!chosen, candidate.software)
    });
}

/// Les cartes de l'instance Direct3D 12, dans l'ordre des essais.
#[cfg(target_os = "windows")]
pub(crate) fn candidates(
    hal: &wgpu::hal::dx12::Instance,
    device_id_filter: Option<u32>,
) -> Vec<Candidate> {
    use windows::Win32::Graphics::Dxgi::{
        DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter1, IDXGIFactory6,
    };
    use windows::core::Interface as _;

    // SAFETY: la fabrique DXGI de l'instance n'est que lue, pendant que `hal` la tient.
    let factory = unsafe { hal.raw_factory4() };
    // DXGI 1.6 (Windows 10 1803) : l'ordre haute performance ; avant, celui d'`EnumAdapters1`.
    let by_preference = factory.cast::<IDXGIFactory6>().ok();
    // Quelques cartes par poste, une liste par sélection.
    let mut candidates = Vec::with_capacity(4);
    for index in 0.. {
        let adapter: windows::core::Result<IDXGIAdapter1> = match &by_preference {
            // SAFETY: appel COM sur la fabrique vivante ; l'adaptateur rendu est possédé.
            Some(factory) => unsafe {
                factory.EnumAdapterByGpuPreference(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            },
            // SAFETY: idem, ordre d'énumération classique.
            None => unsafe { factory.EnumAdapters1(index) },
        };
        let adapter = match adapter {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(error) => {
                log::warn!("DXGI adapter {index} not listed: {error}");
                break;
            }
        };
        // SAFETY: `GetDesc1` remplit une description par valeur ; aucun pointeur n'en sort.
        let desc = match unsafe { adapter.GetDesc1() } {
            Ok(desc) => desc,
            Err(error) => {
                log::warn!("DXGI adapter {index} without description: {error}");
                continue;
            }
        };
        let length = desc
            .Description
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..length]);
        let luid = (u64::from(desc.AdapterLuid.HighPart.cast_unsigned()) << 32)
            | u64::from(desc.AdapterLuid.LowPart);
        let software = desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0.cast_unsigned() != 0;
        push_distinct(
            &mut candidates,
            Candidate {
                luid,
                name,
                vendor: desc.VendorId,
                device: desc.DeviceId,
                subsystem: desc.SubSysId,
                revision: desc.Revision,
                dedicated_memory: desc.DedicatedVideoMemory,
                software,
            },
        );
    }
    order(&mut candidates, device_id_filter);
    candidates
}

/// Le `LUID` DXGI d'un LUID rangé en `u64` par [`candidates`].
#[cfg(target_os = "windows")]
pub(crate) fn luid(packed: u64) -> windows::Win32::Foundation::LUID {
    let [l0, l1, l2, l3, h0, h1, h2, h3] = packed.to_le_bytes();
    windows::Win32::Foundation::LUID {
        LowPart: u32::from_le_bytes([l0, l1, l2, l3]),
        HighPart: i32::from_le_bytes([h0, h1, h2, h3]),
    }
}

#[cfg(test)]
mod tests {
    use super::{Candidate, PreferredRule, order, push_distinct};

    fn card_with_vram(
        name: &str,
        luid: u64,
        device: u32,
        dedicated_memory: usize,
        software: bool,
    ) -> Candidate {
        Candidate {
            luid,
            name: name.to_owned(),
            vendor: if software { 0x1414 } else { 0x1002 },
            device,
            subsystem: 0,
            revision: 0,
            dedicated_memory,
            software,
        }
    }

    fn card(name: &str, luid: u64, device: u32, software: bool) -> Candidate {
        Candidate {
            luid,
            name: name.to_owned(),
            vendor: if software { 0x1414 } else { 0x10de },
            device,
            subsystem: 0,
            revision: 0,
            dedicated_memory: if software { 0 } else { 8 << 30 },
            software,
        }
    }

    fn names(candidates: &[Candidate]) -> Vec<&str> {
        candidates
            .iter()
            .map(|candidate| candidate.name.as_str())
            .collect()
    }

    /// Hybrid desktop (RX 7900 XT 20 GB + Ryzen iGPU 485 MiB):
    /// seule la RX 7900 XT est préférée (avec ou sans `ZED_DEVICE_ID`) ; un PC avec iGPU seul
    /// ou `ZED_DEVICE_ID` pointant sur l'iGPU garde l'iGPU en préféré.
    #[test]
    fn preferred_rule_isolates_discrete_card_from_igpu_without_penalizing_igpu_only_pcs() {
        let rx_7900_xt = card_with_vram(
            "AMD Radeon RX 7900 XT",
            0x10832,
            0x744c,
            20_420 << 20,
            false,
        );
        let ryzen_igpu =
            card_with_vram("AMD Radeon(TM) Graphics", 0x1282c, 0x164e, 485 << 20, false);
        let warp = card_with_vram("Microsoft Basic Render Driver", 0x127b8, 0x008c, 0, true);
        let hybrid = [rx_7900_xt, ryzen_igpu, warp];

        let (with_filter, saw_discrete) =
            PreferredRule::from_candidates(&hybrid, Some(0x744c), false);
        assert!(saw_discrete);
        assert!(with_filter.matches(&hybrid[0]));
        assert!(!with_filter.matches(&hybrid[1]));
        assert!(!with_filter.matches(&hybrid[2]));

        let (without_filter, saw_discrete) = PreferredRule::from_candidates(&hybrid, None, false);
        assert!(saw_discrete);
        assert!(without_filter.matches(&hybrid[0]));
        assert!(!without_filter.matches(&hybrid[1]));

        let (forced_igpu, _) = PreferredRule::from_candidates(&hybrid, Some(0x164e), false);
        assert!(!forced_igpu.matches(&hybrid[0]));
        assert!(forced_igpu.matches(&hybrid[1]));

        let igpu_only = [
            card_with_vram("AMD Radeon(TM) Graphics", 0x1282c, 0x164e, 485 << 20, false),
            card_with_vram("Microsoft Basic Render Driver", 0x127b8, 0x008c, 0, true),
        ];
        let (rule_igpu_only, saw_discrete) =
            PreferredRule::from_candidates(&igpu_only, None, false);
        assert!(!saw_discrete);
        assert_eq!(rule_igpu_only, PreferredRule::AllHardware);
        assert!(rule_igpu_only.matches(&igpu_only[0]));
        assert!(!rule_igpu_only.matches(&igpu_only[1]));

        // Si `ZED_DEVICE_ID` cible la RX 7900 XT ou qu'un discret a déjà été vu sur une autre
        // passe, un iGPU seul dans cette passe reste reporté (jamais dégradé en AllHardware).
        let (missing_filter, _) = PreferredRule::from_candidates(&igpu_only, Some(0x744c), false);
        assert_eq!(missing_filter, PreferredRule::ByDeviceId(0x744c));
        assert!(!missing_filter.matches(&igpu_only[0]));

        let (known_discrete, _) = PreferredRule::from_candidates(&igpu_only, None, true);
        assert!(!known_discrete.matches(&igpu_only[0]));
    }

    /// Hybrid laptop: DXGI lists the integrated Radeon first in classic order, while
    /// l'ordre haute performance met la RTX en tête ; WARP passe toujours après le matériel.
    #[test]
    fn hardware_keeps_dxgi_preference_order_and_software_comes_last() {
        let mut list = vec![
            card("Microsoft Basic Render Driver", 0x17cc5, 0x008c, true),
            card("NVIDIA GeForce RTX 4070 Laptop GPU", 0x17d2e, 0x2820, false),
            card("AMD Radeon(TM) Graphics", 0x14f7b, 0x15bf, false),
        ];
        order(&mut list, None);
        assert_eq!(
            names(&list),
            [
                "NVIDIA GeForce RTX 4070 Laptop GPU",
                "AMD Radeon(TM) Graphics",
                "Microsoft Basic Render Driver"
            ]
        );
    }

    #[test]
    fn the_remembered_card_is_tried_first() {
        let mut list = vec![
            card("NVIDIA GeForce RTX 4070 Laptop GPU", 0x17d2e, 0x2820, false),
            card("AMD Radeon(TM) Graphics", 0x14f7b, 0x15bf, false),
        ];
        order(&mut list, Some(0x15bf));
        assert_eq!(
            names(&list),
            [
                "AMD Radeon(TM) Graphics",
                "NVIDIA GeForce RTX 4070 Laptop GPU"
            ]
        );
    }

    // Windows 11 sans GPU matériel, session graphique VirtIO DOD. DXGI donne d'abord
    // un alias sans drapeau logiciel, écarté par wgpu-hal dans `expose_adapter`.
    #[test]
    fn warp_keeps_the_luid_exposed_by_wgpu() {
        let warp = |luid| card("Microsoft Basic Render Driver", luid, 0x008c, true);
        let mut alias = warp(0x670f);
        alias.software = false;
        let mut list = Vec::new();
        push_distinct(&mut list, alias);
        push_distinct(&mut list, warp(0x67e8));
        assert_eq!(list[0].luid, 0x67e8);
        assert!(list[0].software);
    }

    /// Same RTX 4070 SUPER reported under two LUIDs, and a single LUID reported twice.
    #[test]
    fn a_card_listed_twice_is_tried_once() {
        let mut list = Vec::new();
        push_distinct(
            &mut list,
            card("NVIDIA GeForce RTX 4070 SUPER", 0x14efc, 0x2783, false),
        );
        push_distinct(
            &mut list,
            card("NVIDIA GeForce RTX 4070 SUPER", 0x23f2f, 0x2783, false),
        );
        push_distinct(
            &mut list,
            card("NVIDIA GeForce RTX 4070 SUPER", 0x14efc, 0x2783, false),
        );
        push_distinct(
            &mut list,
            card("Microsoft Basic Render Driver", 0x17cc5, 0x008c, true),
        );
        assert_eq!(list[0].luid, 0x14efc);
        assert_eq!(
            names(&list),
            [
                "NVIDIA GeForce RTX 4070 SUPER",
                "Microsoft Basic Render Driver"
            ]
        );
    }
}
