# Startup whole-resource transition guard

A resource restored to `COMMON` can remain in the list's tracked states. Closing
the list previously emitted a `COMMON`-to-`COMMON` transition, which D3D12
rejects. The whole-resource helper now omits transitions with equal states.
This does not establish the cause of a particular device removal.

On Linux, at base revision `2863d4adbd8ff026380e74df0caa7e6b3956123c`,
`python3 -B tests/startup_transition_barrier_check.py` failed the equal-state
assertion with the original helper. With the guard applied, the same command
passed and also checked that a different-state transition is still recorded.
The fixture compiles the production helper against a recording test double; it
does not exercise a Windows driver or the D3D12 runtime.
