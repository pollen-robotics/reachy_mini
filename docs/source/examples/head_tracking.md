# Head Tracking

This example enables daemon-side head tracking: Reachy Mini turns its head to follow the closest face, aiming at the lower third of the face. Detection runs inside the daemon (YuNet on ONNX Runtime), so the script only toggles tracking and polls the latest face target.

Run with:
```bash
python head_tracking.py
```

`start_head_tracking(weight=...)` accepts a blend factor: `1.0` lets tracking own the head, `0.0` pauses detection (freeing the head and CPU) without stopping the tracker — useful to hand the head back to an application between conversation turns.

`start_head_tracking(sound=...)` (default `True`) also uses the microphone array: the head turns toward a voice when no face is visible, and toward someone talking from the side while the tracked face stays silent. Pass `sound=False` to track faces only, for instance in a noisy room. Calling `start_head_tracking` again while tracking runs switches it on the fly.

Limits of voice following: the microphone array reports a direction and whether it hears speech, not who is speaking.

- A TV, radio or podcast pulls the head like a person. When the head finds no face toward a voice that keeps talking, it ignores that direction for 30 s, then the source can pull it again.
- The array cannot tell front from back: a voice behind the robot is taken as coming from the side, or from straight ahead when it is right behind (the head then looks up and finds nobody).
- In a quiet room the array sometimes reports speech straight ahead; the head may then look up briefly.

<literalinclude>
{"path": "../../../examples/head_tracking.py",
"language": "python",
"start-after": "START doc_example",
"end-before": "END doc_example"
}
</literalinclude>
