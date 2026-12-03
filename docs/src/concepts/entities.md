---
title: "Entities and Data Flow"
description: "Store, share, and observe state with GPUI entities."
---

# Entities and Data Flow

Store state in an entity when different parts of your app need to read, update,
or observe it. GPUI keeps the state in `App`, manages its lifetime, and delivers
notifications and events. Keep an `Entity<T>` handle and pass a context to
access the state.

The [ownership example][ownership] creates two `Counter` entities. The first
emits a change; the second doubles the increment and adds it to its own count.

```rust
{{#include ../../../crates/gpui/examples/ownership_post.rs:24:42}}
```

## Create an entity {#create-an-entity}

Call `cx.new` to create an entity and get its `Entity<T>` handle. The
constructor receives the new entity's `Context<T>`. Here the second counter
uses its context to subscribe to changes from the first and to read the
first counter's initial value.

## Read and update state {#read-and-update-state}

Call `counter.read(cx)` with `&App` to borrow the current state. Anyone holding
a handle to that entity reads the same state, not a copy.

Call `counter.update(cx, ...)` to change the state. Inside the closure, use the
`&mut Counter` and `&mut Context<Counter>` it receives. Don't read or update the
same entity through its handle while the update closure is running.

## Break reference cycles with `WeakEntity` {#weak-entity}

Use `entity.downgrade()` for a reference that should not keep the target alive,
such as a child pointing back to its parent. Cloning an `Entity<T>` creates
another strong handle, not a copy of the state. If two entities hold strong
handles to each other, both stay alive even after the rest of the app drops
its handles.

Call `WeakEntity<T>::upgrade()` to get a strong handle, or `None` if the entity
is gone. You can also call `update` or `read_with` on the weak handle and handle
the error if the entity no longer exists.

## Observe state changes {#observe-state-changes}

Call `cx.notify()` when a state change affects rendering or needs to reach
observers. GPUI invalidates rendering that depends on the entity and runs
callbacks registered with `cx.observe` as it processes the update. A mutation
inside `update` doesn't call `notify` on its own.

Use `cx.observe` when the listener needs to read the latest state rather than
receive a payload describing each change.

## Send typed events {#send-typed-events}

Use an event when listeners need to know what happened, not only that state
changed. Implement `EventEmitter<Event>` on the emitting type, call
`cx.emit(event)` in its update, and register a listener with `cx.subscribe`.
In this example, `Counter` implements `EventEmitter<Change>` and emits a
`Change` with an `increment` of `2`. GPUI delivers the event after the update
closure finishes, so the subscriber's count is already `4` by the assertion.

Emitting an event does not replace `cx.notify()`. The two calls address
different listeners: observers of the entity and subscribers to the event type.

## Keep subscriptions alive {#keep-subscriptions-alive}

Keep the `Subscription` that `cx.observe` or `cx.subscribe` returns for as long
as you need the callback. Dropping it unregisters the callback. The ownership
example detaches it instead. For a subscription you want to unregister when
its owner drops, store the handle in a field, as the
[testing example][testing] does with `_subscription`.

[ownership]: https://github.com/zed-industries/gpui/blob/main/crates/gpui/examples/ownership_post.rs
[testing]: https://github.com/zed-industries/gpui/blob/main/crates/gpui/examples/testing.rs
