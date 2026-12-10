//! BUBBLE: portées d'erreur wgpu autour d'un travail GPU, pour rendre ses erreurs à celui qui
//! l'a fait au lieu du gestionnaire du device partagé.
//!
//! Le device sert à plusieurs fenêtres et au jeu. Sans portée, une erreur de validation arrive
//! au gestionnaire d'erreurs du device (`DeviceErrorState`), qui ne sait pas à qui elle revient.
//! Les portées de wgpu sont une pile par fil, et une erreur est levée sur le fil qui appelle :
//! ce qui est fait entre `push` et `pop`, sur ce fil, est donc attribué exactement.
//!
//! wgpu panique si les portées d'un fil ne sont pas retirées dans l'ordre inverse de leur pose
//! (`pop_error_scope_checked`). Une `ErrorScopes` vit donc le temps d'un appel, jamais d'une
//! frame à l'autre ; ses deux gardes se lâchent dans cet ordre, `pop` appelé ou non.
//!
//! Coût par usage, celui de l'API de wgpu : quatre verrous brefs, deux compteurs du device et
//! deux petites allocations (la future de chaque `pop`).

/// Deux portées (validation, mémoire) posées sur le fil courant. Dans le navigateur, wgpu ne
/// rend le résultat d'une portée qu'au tour suivant de la boucle d'événements : rien n'est posé,
/// les erreurs vont au gestionnaire du device.
pub(crate) struct ErrorScopes {
    // Ordre des champs : celui de leur destruction, la dernière portée posée d'abord.
    #[cfg(not(target_family = "wasm"))]
    out_of_memory: wgpu::ErrorScopeGuard,
    #[cfg(not(target_family = "wasm"))]
    validation: wgpu::ErrorScopeGuard,
}

impl ErrorScopes {
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn push(device: &wgpu::Device) -> Self {
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out_of_memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        Self {
            out_of_memory,
            validation,
        }
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn push(_device: &wgpu::Device) -> Self {
        Self {}
    }

    /// Retire les portées et rend le texte de la première erreur capturée. Le texte n'est
    /// composé que sur ce chemin d'échec.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn pop(self) -> Option<String> {
        let out_of_memory = resolved(self.out_of_memory.pop());
        let validation = resolved(self.validation.pop());
        validation.or(out_of_memory)
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn pop(self) -> Option<String> {
        None
    }
}

/// Le moteur natif de wgpu rend le résultat d'une portée tout de suite : la future est prête
/// au premier `poll`. Si elle ne l'était pas, on ne saurait pas si le travail est juste : c'est
/// un échec.
#[cfg(not(target_family = "wasm"))]
fn resolved(scope: impl Future<Output = Option<wgpu::Error>>) -> Option<String> {
    let mut scope = std::pin::pin!(scope);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match scope.as_mut().poll(&mut context) {
        std::task::Poll::Ready(error) => error.map(|error| error.to_string()),
        std::task::Poll::Pending => Some("GPU error scope did not resolve".to_owned()),
    }
}
