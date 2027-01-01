# X / Twitter thread draft (6 tweets, each ≤270 characters)

## Tweet 1/6

Computer-use agents ask a VLM where to click. On Windows the OS already knows: UI Automation gives exact control rectangles. NeuroCU treats that as proprioception — a text brain reads the UIA tree, and a VLM wakes only when pixels are all there is.

## Tweet 2/6

Dual-brain routing: when UIA is reachable, a plain text LLM gets a compact table (index, type, name, enabled, bbox) and answers with a reference like index 12. No image, no guessed pixel. The VLM stays asleep until a canvas shows up.

## Tweet 3/6

When vision is needed it gets a foveal packet: a low-res gridded overview, at most 3 native-resolution crops, and a Top-K candidate table. The model can request a new crop (FOVEATE) without touching the mouse.

## Tweet 4/6

Saccadic suppression: before a scroll, the runtime posts what it expects to move and masks that region. Its own scrolling stops startling it. A real popup outside the mask still gets noticed.

## Tweet 5/6

"Ignore the dancing ads, click Save." An interrupt circuit breaker lets the plan finish on animated pages, then re-checks only the target button at fire time. TargetRef rebinding means a moved window still gets the right click.

## Tweet 6/6

No benchmark numbers yet — pre-registration and a reproducible harness come first, raw logs with the results. Contracts and the vision layer are in the repo today. Repo link: TBD (insert after publishing). https://github.com/neurocu-dev
