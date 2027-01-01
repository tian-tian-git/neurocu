# Hacker News submission draft

## Title

Show HN: NeuroCU – let Windows UIA tell the model where to click

## Body

Most computer-use agents run the same loop: screenshot the whole screen, send it to a vision model, ask where to click, click, repeat. On a Windows desktop that loop ignores something the operating system already knows.

UI Automation exposes standard controls as rectangles with a name, control type, automation id and enabled state. NeuroCU treats that as proprioception: you do not look at your hand to know where your fingers are. When a control is reachable through UIA, the planner gets a compact text table (index, type, name, enabled, bbox) and answers with a reference such as "index 12" instead of a guessed pixel. A VLM is only woken for self-drawn surfaces: canvases, games, remote desktops.

When vision is needed it gets a foveated packet: a low-resolution gridded overview, at most three native-resolution crops, and the same candidate table.

Three more ideas from vision science. Saccadic suppression masks the pixel changes our own scroll is about to cause, so the agent stops interrupting itself. An interrupt circuit breaker tolerates ambient animation ("ignore the dancing ads, click Save") and re-checks only the target button right before the click. And every action is graded on an L1–L5 evidence ladder, with critical actions requiring a hash-bound human approval token.

Status: the contracts and the foveal vision layer are in the repo; the rest is landing behind them. I am not posting benchmark numbers yet. The harness and pre-registration ship with the repo, and results will be published with raw logs. Feedback on the design, especially from people running local VLMs on Windows, is welcome.

Repo link: TBD (insert after publishing)

GitHub: https://github.com/neurocu-dev
