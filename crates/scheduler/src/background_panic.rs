// BUBBLE: une panique de fond doit rester en deçà des rappels natifs et de ses attentes.

use async_task::Runnable;
use futures::FutureExt as _;
use std::{
    any::Any,
    future::Future,
    panic::{AssertUnwindSafe, Location, catch_unwind, resume_unwind},
    sync::OnceLock,
};

use crate::RunnableMeta;

type Handler = fn(&'static Location<'static>, &(dyn Any + Send), bool);

static HANDLER: OnceLock<Handler> = OnceLock::new();

/// Installe le rapporteur de l'application. Pour un travail non isolé, le rapporteur peut
/// terminer le processus avant que son état soit réutilisé.
pub fn set_background_panic_handler(handler: Handler) {
    let _ = HANDLER.set(handler);
}

/// Frontière des files de fond natives. Les rappels de l'interface gardent leur propre politique.
pub fn run_background_runnable(runnable: Runnable<RunnableMeta>) {
    let location = runnable.metadata().location;
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| runnable.run())) {
        report(location, payload.as_ref(), true);
        // Un payload opaque peut avoir un destructeur qui panique. Sur ce seul chemin, le
        // garder évite une seconde panique à la frontière native.
        std::mem::forget(payload);
    }
}

pub(crate) async fn guard<F: Future>(
    work: F,
    location: &'static Location<'static>,
    fallback: Option<impl FnOnce() -> F::Output>,
) -> F::Output {
    match AssertUnwindSafe(work).catch_unwind().await {
        Ok(value) => value,
        Err(payload) => {
            // Rapporter avant qu'async-task puisse réveiller l'attente avec une annulation.
            if let Some(fallback) = fallback {
                report(location, payload.as_ref(), false);
                // Même raison qu'à la frontière native. Les payloads usuels se libèrent.
                if !payload.is::<&str>() && !payload.is::<String>() {
                    std::mem::forget(payload);
                }
                fallback()
            } else {
                report(location, payload.as_ref(), true);
                resume_unwind(payload)
            }
        }
    }
}

#[cold]
fn report(location: &'static Location<'static>, payload: &(dyn Any + Send), terminal: bool) {
    if let Some(handler) = HANDLER.get() {
        handler(location, payload, terminal);
    } else {
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        log::error!(
            "background task panicked at {location}: {}",
            message.unwrap_or("opaque panic")
        );
    }
}
