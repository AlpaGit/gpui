---
title: Actions and Key Bindings
description: Bind keys to typed actions, handle them in the focused view, and dispatch them from code.
---

# Actions and Key Bindings

Bind a shortcut to a typed action, then handle that action in the focused part
of the window. The [input example][input] binds `Backspace` to an action that
edits the text in `TextInput`.

From the repository root, run:

```sh
cargo run --manifest-path crates/gpui/Cargo.toml --example input
```

Type into the input and press Backspace to delete the previous character, or
select text first to delete the selection.

## Define actions {#define-actions}

```rust
{{#include ../../../crates/gpui/examples/input.rs:19:37}}
```

Use `actions!` for actions without data. Here it generates the unit struct
`Backspace` and registers it as `text_input::Backspace`. Use the `Action` derive
when the handler needs data. The derive requires `Clone` and `PartialEq`. For
actions with fields, it also requires `serde::Deserialize` and
`schemars::JsonSchema` unless you add `#[action(no_json)]`. You can still bind an
action marked `no_json` to keys in Rust, but you can't supply its data from JSON.

## Handle actions in a view {#handle-actions}

```rust
{{#include ../../../crates/gpui/examples/input.rs:639:675}}
```

Register a handler on an element with `.on_action(...)`. The type of the
closure's action parameter determines which action it handles. Wrap the handler
in `cx.listener(...)` to give it mutable access to the view and its
`Context<T>`. `Self::backspace` receives `&Backspace`, so GPUI calls it for that
action.

## Set a key context {#key-contexts}

The input example sets `.key_context("TextInput")`, but its bindings don't
require that context. The [testing example][testing] uses
`.key_context("Counter")` and binds its arrow keys with `Some("Counter")`, so
they match only when `Counter` is on the path from the window root to the
focused element. Setting a key context doesn't set focus or register a handler.

## Bind keys and set initial focus {#bind-keys}

```rust
{{#include ../../../crates/gpui/examples/input.rs:757:771}}
```

Call `cx.bind_keys(...)` on `App` to add bindings. Each `KeyBinding::new(...)`
takes a keystroke or space-separated sequence, an action value, and an
optional context predicate. Use `None` when a binding should not require a key
context, as the input example does. The dispatched action still needs a
handler.

To give the view initial focus, create a `FocusHandle`, attach it to the
element with `.track_focus(...)`, and focus it. The input example calls
`window.focus(&view.text_input.focus_handle(cx), cx)` after opening the window.
If a shortcut doesn't fire, check that the path to the focused element matches
the binding and includes the handler.

## Understand dispatch order {#dispatch-order}

When more than one binding matches, GPUI tries the deepest match first. At the
same depth, a later binding takes priority. A binding with no context predicate
is eligible at the deepest level. If an action doesn't consume the event, GPUI
can try the next matching binding.

When the input starts a multi-key sequence, GPUI can hold the keystrokes
while it waits for the rest.

Use `.capture_action(...)` to handle an action during capture, from the window
root toward the focused element. The action then bubbles back toward the root
through `.on_action(...)` handlers. A bubble handler stops propagation by
default. Call `cx.propagate()` in the handler to let dispatch continue.

## Dispatch an action from code {#dispatch-from-code}

To dispatch to the element that has focus when you make the call, queue the
action with `window.dispatch_action(Backspace.boxed_clone(), cx)`. To dispatch
immediately to a specific rendered element without changing focus, use
`FocusHandle::dispatch_action`. For example, the [window test](./testing.md#simulate-input)
dispatches `Increment` to the counter's focus handle. Neither method looks up
a key binding or requires a matching key context.

[input]: https://github.com/zed-industries/gpui/blob/main/crates/gpui/examples/input.rs
[testing]: https://github.com/zed-industries/gpui/blob/main/crates/gpui/examples/testing.rs
