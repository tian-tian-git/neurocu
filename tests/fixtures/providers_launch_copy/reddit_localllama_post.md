# Reddit r/LocalLLaMA post draft

**Suggested title:** NeuroCU: a dual-brain computer-use runtime where a small text model reads the Windows UIA tree and the VLM only wakes up for canvases

---

Hi r/LocalLLaMA,

I have been building a computer-use runtime called **NeuroCU** and wanted to share the design with people who actually run local VLMs, because the architecture is aimed squarely at the pain of full-screenshot agent loops: image tokens, prefill time, and context that fills up with screenshots that mostly show buttons.

This is a design write-up and a status report, not a benchmark claim. No performance numbers yet — more on that at the end.

## The loop everyone starts with

Screenshot the whole display → send it to a vision-language model → ask "where do I click?" → click → repeat.

It works in demos. On a real Windows desktop it has four problems:

1. **It guesses geometry the OS already knows.** A Save button is a `ButtonControl` with a bounding rectangle, a name, an automation id and an enabled state. Reading that from pixels with a VLM (or OCR) is a lossy re-derivation of facts that were exact before the screenshot existed.
2. **It pays vision prices for text decisions.** Most business apps are tables of controls, not paintings. For a local setup that means thousands of image tokens and seconds of prefill to pick row 12 of a grid.
3. **It gets scared by its own scrolling.** When the agent scrolls, pixels move. A naive change detector flags that as "the world changed", cancels the in-flight plan and replans. On pages with clocks, carousels and tickers this can turn into an interrupt loop where the model is called again and again and nothing gets executed.
4. **It clicks the past.** Coordinates are bound when the plan is written and executed a few hundred milliseconds later. Windows move, layouts reflow, and the button is no longer where the plan said it was.

## The idea: proprioception before pixels

You do not look at your hand to know where your fingers are. On Windows, UI Automation is the proprioceptive channel. It reports each control's rectangle, type, name, automation id, enabled state and parent chain in tens of milliseconds, with no model tokens and no OCR error.

So the primary observation for a desktop step is not an image. It is a compact table like:

```
#7 [ButtonControl] "Save" bbox=[1180,812,1276,844] enabled=True
#8 [EditControl] "File name:" bbox=[420,812,900,844] enabled=True
#12 [ListItem] "Q4_report.xlsx" bbox=[430,300,760,330] enabled=True
```

The planner sees the task, the foreground window title, at most 40 candidate rows and at most 8 lines of narrative history. Crucially, the history never contains coordinates — only things like "clicked Save, result verified" — so the model cannot copy a stale point.

## Dual-brain routing: the part that matters for local models

The runtime has two brains behind a router.

**Semantic brain (text-only, cheap).** When UIA is reachable, a plain text LLM — could be a small local model, could be string matching for routine steps — reads the table and answers with a *reference*: `{"action":"click","target":{"by":"index","value":12}}`. No image is sent. For local inference this is the interesting mode: text prefill instead of image prefill, a short prompt instead of a 1920x1080 screenshot, and the model never has to produce a pixel coordinate, so coordinate hallucination stops being a failure mode.

**Foveal brain (vision, expensive).** Only when the target lives on a self-drawn surface — a canvas, a game, a PDF rendered as an image, an unknown web widget — does the router wake a VLM. And even then the VLM does not get a raw full-resolution frame.

If you are running Qwen3-VL or UI-TARS locally, that is the role they would play here: the foveal specialist, called when UIA is blind, not the every-step workhorse. The text brain can be a much smaller model, or even a local one on the same box.

## Foveal packing

The visual packet is built like a retina with a fovea:

- a low-resolution overview of the whole screen with a coordinate grid drawn on it;
- at most three native-resolution crops around the regions that matter (cursor, focused control, biggest change);
- the Top-K candidate table of UIA elements with exact pixel boxes.

The model can also emit a `FOVEATE` action — a pure saccade that requests a new high-resolution crop of a region without touching the OS. Crops carry their metadata, so a point seen inside a crop maps back to exact screen pixels.

## Don't let the agent scare itself

Before any scroll or drag is dispatched, the runtime posts a motor event describing what it expects to change and how tiles should shift. For a short window afterwards, a saccadic gate masks that expected self-motion. Changes inside the mask are caused by us and ignored by the attention system. Changes outside it — a popup, a toast, an error dialog — still trigger an orienting reflex.

This is the corollary-discharge idea from vision science applied to pixel diffs: the agent's own tail should not startle it.

## "Ignore the dancing ads, click Save"

On a page with relentless ambient animation, an interrupt-driven agent can spend its whole budget replanning. NeuroCU counts consecutive external interruptions and, after a threshold, fuses the interrupt circuit breaker: the current slow plan is allowed to finish instead of being cancelled. Safety is not traded away — immediately before the mouse button goes down, the runtime re-verifies only the target itself (still there, still enabled, still the same control) rather than re-planning the whole task.

## Fire-time rebinding

Plans never carry coordinates as their primary output. They carry a `TargetRef` — `by_index(12)`, `by_automation_id("btnSave")`, or `by_name("Save", context_hint="Ribbon > Home")`. A fire-time binder resolves that reference against the newest UIA tree in the last milliseconds before dispatch. Twin buttons are disambiguated by parent chain plus context hint; if that is still ambiguous, the runtime takes a small local crop and asks the vision brain to point inside that crop, never a full-screen replan.

## Evidence, not self-report

Every action declares what it expects: which regions should change, which must stay stable, which text should appear. A verifier watches until the prediction settles, computes a surprise score, and grades the outcome on a ladder:

- L1 dispatched
- L2 OS acknowledged
- L3 expected pixels changed
- L4 local UI postcondition holds
- L5 independent business truth (for example, the saved file hash matches)

Critical actions — payments, bulk deletion, sending messages, publishing — need a human approval token bound to a hash of the exact action. Changing a coordinate by one pixel invalidates the token.

## What is actually in the repo today

I want to be precise about this. The frozen contracts (geometry, UI element, target reference, action, evidence levels) and the vision layer (screen capture, saliency, foveal packer, change atlas) exist. Proprioception, drivers, the saccadic gate, the router, the binder, the verifier and the safety gate are being built behind those same contracts. The repository also ships a model-adapter package that parses the 2027 protocols of Anthropic, OpenAI Responses, Gemini, UI-TARS, Qwen3-VL and Qwen-CUA into the same action type, with coordinate-space conversions and safety-check gating covered by offline tests.

## Honesty section

There are no benchmark numbers in this post because there are no published NeuroCU benchmark numbers yet. The plan is pre-registration first, then a harness with paired seeds and intention-to-treat denominators, then raw logs with the results — including the ablations that do not flatter the design. "TBD — reproducible harness included" is the current result column.

## What I would like feedback on

1. If you run a local text model as the UIA brain, what prompt format keeps it reliable on a 40-row table? I am currently asking for one compact JSON object or array.
2. Is there a Windows control surface where UIA is technically present but practically useless, and how do you detect it cheaply?
3. For local VLMs: do you prefer three native crops plus a gridded overview, or one downscaled full frame? The foveal packet is a bet that the former wins on small text.

Repo link: TBD (insert after publishing)

GitHub: https://github.com/neurocu-dev
