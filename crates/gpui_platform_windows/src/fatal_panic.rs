use std::{
    any::Any,
    cell::Cell,
    panic::{AssertUnwindSafe, catch_unwind},
};

// BUBBLE: une panique qui atteint la frontière Win32 est terminale. La laisser franchir
// l'ABI provoquerait un abandon avant que l'application puisse proposer une relance.
type Handler = fn(&(dyn Any + Send)) -> !;

thread_local! {
    static HANDLER: Cell<Option<Handler>> = const { Cell::new(None) };
}

/// Sets the callback for terminal Rust panics at GPUI's Win32 window procedures on this thread.
/// The callback must terminate the process. Caught panics inside the application never reach it.
pub fn set_fatal_panic_handler(handler: Handler) {
    HANDLER.set(Some(handler));
}

pub(crate) fn boundary<T>(callback: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(callback)) {
        Ok(result) => result,
        Err(payload) => finish(payload.as_ref()),
    }
}

#[cold]
fn finish(payload: &(dyn Any + Send)) -> ! {
    if let Ok(Some(handler)) = HANDLER.try_with(Cell::get) {
        handler(payload);
    }
    std::process::abort();
}
