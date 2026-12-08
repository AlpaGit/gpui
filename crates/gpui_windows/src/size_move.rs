// BUBBLE: machine d'état du déplacement / redimensionnement modal Win32 (`WM_ENTERSIZEMOVE`,
// `WM_MOVING`, `WM_SIZING`, `WM_MOVE`, `WM_SIZE`, `WM_EXITSIZEMOVE`, `WM_ENTERMENULOOP`).
// Reporte `bounds_changed` (`callbacks.moved`) à la sortie de la boucle modale au lieu de
// reconstruire toute l'interface à chaque pixel déplacé, tout en laissant le fil vsync et
// `WM_PAINT` présenter normalement pendant le geste. Borne le drainage de `main_receiver` au
// budget d'une frame (16 ms) lorsqu'aucun `WM_MOVING` n'est en attente, ou 2 ms sinon.
use std::{
    sync::atomic::{AtomicU8, Ordering},
    time::Duration,
};

use windows::Win32::UI::WindowsAndMessaging::{SC_MOVE, SC_SIZE};

/// Cadence du minuteur de secours dans la boucle modale (60 Hz au lieu de `USER_TIMER_MINIMUM`
/// 10 ms = 100 Hz) : draine `main_receiver` sans saturer la pompe Win32.
pub(crate) const SIZE_MOVE_LOOP_TIMER_MS: u32 = 16;

/// Budget maximal par battement de minuteur lorsqu'aucun `WM_MOVING` n'attend dans la file :
/// une frame entière (16 ms) pour drainer les messages réseau et minuteries sans retard.
pub(crate) const FRAME_TIMER_TASK_BUDGET: Duration = Duration::from_millis(16);

/// Budget maximal par battement de minuteur lorsqu'un `WM_MOVING` attend dans la file :
/// cède rapidement la main à la boucle modale tout en gardant le fil principal vivant.
pub(crate) const MOVE_TIMER_TASK_BUDGET: Duration = Duration::from_millis(2);

const FLAG_DESTROYED: u8 = 1 << 0;

/// Drapeaux atomiques partagés entre `WindowsWindowState` (fil UI) et `TrackedWindow` (fil vsync),
/// regroupés dans un unique `AtomicU8` pour n'ajouter aucune allocation par fenêtre.
pub(crate) struct TrackedWindowFlags(AtomicU8);

impl TrackedWindowFlags {
    pub(crate) fn new() -> Self {
        Self(AtomicU8::new(0))
    }

    pub(crate) fn mark_destroyed(&self) {
        self.0.fetch_or(FLAG_DESTROYED, Ordering::Release);
    }

    pub(crate) fn is_destroyed(&self) -> bool {
        self.0.load(Ordering::Acquire) & FLAG_DESTROYED != 0
    }
}

/// Indice de commande système (`SC_MOVE` / `SC_SIZE`) avant `WM_ENTERSIZEMOVE`.
/// `Clone` + `Copy` : état scalaire rangé dans `Cell<SizeMoveState>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SizeMoveHint {
    Move,
    Size,
}

/// Nature de la boucle modale Win32 active sur la fenêtre.
/// `Clone` + `Copy` : état scalaire rangé dans `Cell<SizeMoveState>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ModalLoopKind {
    #[default]
    None,
    Menu,
    SizeMovePending,
    Moving,
    Sizing,
}

/// Machine d'état pure de la boucle modale d'une fenêtre Win32.
/// `Clone` + `Copy` : rangée dans un `Cell` sans allocation ni risque de double emprunt `RefCell`
/// lors des messages Win32 réentrants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SizeMoveState {
    pending_command: Option<SizeMoveHint>,
    loop_kind: ModalLoopKind,
    moved_deferred: bool,
}

impl SizeMoveState {
    /// Masque les 4 bits bas réservés par Windows sur `WM_SYSCOMMAND`.
    pub(crate) fn on_sys_command(&mut self, wparam: usize) {
        let command = (wparam & 0xFFF0) as u32;
        self.pending_command = match command {
            SC_MOVE => Some(SizeMoveHint::Move),
            SC_SIZE => Some(SizeMoveHint::Size),
            _ => None,
        };
    }

    pub(crate) fn on_enter_size_move(&mut self) {
        self.loop_kind = match self.pending_command.take() {
            Some(SizeMoveHint::Move) => ModalLoopKind::Moving,
            Some(SizeMoveHint::Size) => ModalLoopKind::Sizing,
            None => ModalLoopKind::SizeMovePending,
        };
        self.moved_deferred = false;
    }

    pub(crate) fn on_enter_menu_loop(&mut self) {
        self.pending_command = None;
        self.loop_kind = ModalLoopKind::Menu;
        self.moved_deferred = false;
    }

    pub(crate) fn on_exit_menu_loop(&mut self) {
        if self.loop_kind == ModalLoopKind::Menu {
            self.loop_kind = ModalLoopKind::None;
        }
    }

    pub(crate) fn on_moving(&mut self) {
        if matches!(
            self.loop_kind,
            ModalLoopKind::SizeMovePending | ModalLoopKind::Moving
        ) {
            self.loop_kind = ModalLoopKind::Moving;
        }
    }

    pub(crate) fn on_sizing(&mut self) {
        if matches!(
            self.loop_kind,
            ModalLoopKind::SizeMovePending | ModalLoopKind::Moving | ModalLoopKind::Sizing
        ) {
            self.loop_kind = ModalLoopKind::Sizing;
        }
    }

    /// Renvoie `true` si `callbacks.moved` doit être notifié immédiatement (hors boucle modale).
    /// Pendant un déplacement ou un redimensionnement modal, la notification est reportée à
    /// `WM_EXITSIZEMOVE`.
    pub(crate) fn on_move(&mut self) -> bool {
        match self.loop_kind {
            ModalLoopKind::None | ModalLoopKind::Menu => true,
            ModalLoopKind::SizeMovePending | ModalLoopKind::Moving => {
                self.loop_kind = ModalLoopKind::Moving;
                self.moved_deferred = true;
                false
            }
            ModalLoopKind::Sizing => {
                self.moved_deferred = true;
                false
            }
        }
    }

    /// Budget de drainage de `main_receiver` pour un battement du minuteur modal :
    /// celui d'une frame (16 ms) lorsqu'aucun `WM_MOVING` n'attend, ou 2 ms sinon.
    pub(crate) fn task_budget(&self, moving_pending: bool) -> Duration {
        if moving_pending
            && matches!(
                self.loop_kind,
                ModalLoopKind::Moving | ModalLoopKind::SizeMovePending
            )
        {
            MOVE_TIMER_TASK_BUDGET
        } else {
            FRAME_TIMER_TASK_BUDGET
        }
    }

    /// Quitte la boucle modale et renvoie `true` si un `WM_MOVE` différé doit être purgé.
    pub(crate) fn on_exit_size_move(&mut self) -> bool {
        let notify_moved = self.moved_deferred;
        *self = Self::default();
        notify_moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_move_defers_moved_until_exit() {
        let mut state = SizeMoveState::default();

        state.on_sys_command(SC_MOVE as usize | 2);
        state.on_enter_size_move();
        state.on_moving();
        assert!(!state.on_move());
        assert!(!state.on_move());
        assert!(state.on_exit_size_move());

        // Hors boucle modale : `WM_MOVE` notifie immédiatement.
        assert!(state.on_move());
    }

    #[test]
    fn exit_without_move_does_not_notify_moved() {
        let mut state = SizeMoveState::default();

        state.on_sys_command(SC_MOVE as usize);
        state.on_enter_size_move();
        assert!(!state.on_exit_size_move());
    }

    #[test]
    fn timer_budget_uses_full_frame_unless_moving_is_pending() {
        let mut state = SizeMoveState::default();

        state.on_sys_command(SC_MOVE as usize);
        state.on_enter_size_move();
        assert_eq!(state.task_budget(false), FRAME_TIMER_TASK_BUDGET);
        assert_eq!(state.task_budget(true), MOVE_TIMER_TASK_BUDGET);

        state.on_sizing();
        assert_eq!(state.task_budget(false), FRAME_TIMER_TASK_BUDGET);
        assert_eq!(state.task_budget(true), FRAME_TIMER_TASK_BUDGET);

        state.on_enter_menu_loop();
        assert_eq!(state.task_budget(false), FRAME_TIMER_TASK_BUDGET);
    }

    #[test]
    fn sizing_defers_moved_for_left_or_top_edge_resize() {
        let mut state = SizeMoveState::default();

        state.on_sys_command(SC_SIZE as usize | 8);
        state.on_enter_size_move();
        state.on_sizing();
        assert!(!state.on_move());
        assert!(state.on_exit_size_move());
    }

    #[test]
    fn menu_loop_and_pending_promotion_work() {
        let mut state = SizeMoveState::default();

        // Alt+Espace ouvre le menu système : `WM_MOVE` reste immédiat.
        state.on_enter_menu_loop();
        assert!(state.on_move());
        state.on_exit_menu_loop();

        // Entrée sans `WM_SYSCOMMAND` préalable : promue dès le premier `WM_MOVE`.
        state.on_enter_size_move();
        assert!(!state.on_move());
        assert!(state.on_exit_size_move());
    }

    #[test]
    fn tracked_window_flags_only_skip_destroyed_windows() {
        let flags = TrackedWindowFlags::new();
        assert!(!flags.is_destroyed());
        flags.mark_destroyed();
        assert!(flags.is_destroyed());
    }
}
