// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  EXTERNAL_MAX_OUTPUT_TOKENS,
  getExternalMaxOutputTokens,
  resolveExternalMaxTokensClamp,
} = await import("../src/features/chat/provider-capabilities.ts");

const { DEFAULT_INFERENCE_PARAMS } = await import(
  "../src/features/chat/types/runtime.ts"
);
const { applyPresetParams } = await import(
  "../src/features/chat/presets/preset-policy.ts"
);

// `resolveExternalMaxTokensClamp` is the settings panel's clamp effect with the React
// stripped off (the frontend suite is bare `node --test` with no DOM, so mounting the
// panel is not an option -- see the report). The effect is a thin wrapper: it calls
// this, returns on null, and otherwise persists `{...params, maxTokens: result}`.
//
// What makes it delicate is that it PERSISTS and only ever LOWERS. `isExternalModel`
// is derived from the checkpoint string, while the cap comes from the resolved
// provider; when the provider is momentarily unresolvable the cap collapses to the
// 32,768 fallback, and clamping there destroys a configured override for good.

const AVAILABLE = {
  settingsHydrated: true,
  hasActiveExternalProvider: true,
  isExternalModel: true,
};

test("(a) no clamp while the provider is unresolved, however far over the value is", () => {
  for (const maxTokens of [32769, 65536, 131072, Number.MAX_SAFE_INTEGER]) {
    assert.equal(
      resolveExternalMaxTokensClamp({
        ...AVAILABLE,
        hasActiveExternalProvider: false,
        maxTokens,
        // Exactly what the panel computes with no provider in hand.
        maxTokensMax: EXTERNAL_MAX_OUTPUT_TOKENS,
      }),
      null,
      String(maxTokens),
    );
  }
});

test("(a2) the override survives a provider blink and is restored intact", () => {
  // A user with a 131,072 override on a Custom connection toggles connections off and
  // back on. The middle frame is the dangerous one.
  const configured = 131072;
  const withProvider = getExternalMaxOutputTokens(
    "custom",
    "my-model",
    configured,
  );
  assert.equal(withProvider, configured);

  // Frame 2: provider gone, cap collapses to the fallback.
  const blink = resolveExternalMaxTokensClamp({
    ...AVAILABLE,
    hasActiveExternalProvider: false,
    maxTokens: configured,
    maxTokensMax: getExternalMaxOutputTokens(undefined, undefined, undefined),
  });
  assert.equal(
    blink,
    null,
    "a blank provider list must not lower the override",
  );

  // Frame 3: provider back. Still nothing to do, because frame 2 wrote nothing.
  assert.equal(
    resolveExternalMaxTokensClamp({
      ...AVAILABLE,
      maxTokens: configured,
      maxTokensMax: withProvider,
    }),
    null,
  );
});

test("(b) no clamp before settings have hydrated", () => {
  assert.equal(
    resolveExternalMaxTokensClamp({
      ...AVAILABLE,
      settingsHydrated: false,
      maxTokens: 131072,
      maxTokensMax: EXTERNAL_MAX_OUTPUT_TOKENS,
    }),
    null,
  );
  // Not hydrated AND no provider: still nothing.
  assert.equal(
    resolveExternalMaxTokensClamp({
      ...AVAILABLE,
      settingsHydrated: false,
      hasActiveExternalProvider: false,
      maxTokens: 131072,
      maxTokensMax: EXTERNAL_MAX_OUTPUT_TOKENS,
    }),
    null,
  );
  // A cold browser that hydrates a legitimately-over value only clamps once BOTH
  // the hydration flag and the provider have landed.
  assert.equal(
    resolveExternalMaxTokensClamp({
      ...AVAILABLE,
      maxTokens: 131072,
      maxTokensMax: 65536,
    }),
    65536,
  );
});

test("(c) it clamps when both guards are satisfied and the value genuinely exceeds", () => {
  assert.equal(
    resolveExternalMaxTokensClamp({
      ...AVAILABLE,
      maxTokens: 131073,
      maxTokensMax: 131072,
    }),
    131072,
  );
  // A lowered Custom override is the motivating case: 131,072 down to 8,192.
  assert.equal(
    resolveExternalMaxTokensClamp({
      ...AVAILABLE,
      maxTokens: 131072,
      maxTokensMax: getExternalMaxOutputTokens("custom", "m", 8192),
    }),
    8192,
  );
});

test("(c2) equal and below are left alone, so the boundary writes nothing", () => {
  for (const maxTokens of [1, 64, 32767, 32768]) {
    assert.equal(
      resolveExternalMaxTokensClamp({
        ...AVAILABLE,
        maxTokens,
        maxTokensMax: 32768,
      }),
      null,
      String(maxTokens),
    );
  }
  assert.equal(
    resolveExternalMaxTokensClamp({
      ...AVAILABLE,
      maxTokens: 32769,
      maxTokensMax: 32768,
    }),
    32768,
    "one token over is the first value that writes",
  );
});

test("(d) it converges in one pass, so the effect cannot loop", () => {
  // The effect re-runs on `params`, which it also writes. If feeding the result back
  // ever produced another non-null result, that is an infinite render loop.
  const caps = [64, 8192, 32768, 65536, 131072, Number.MAX_SAFE_INTEGER];
  const starts = [1, 63, 32768, 32769, 131072, Number.MAX_SAFE_INTEGER];

  for (const maxTokensMax of caps) {
    for (const start of starts) {
      let maxTokens = start;
      let passes = 0;
      for (;;) {
        const next = resolveExternalMaxTokensClamp({
          ...AVAILABLE,
          maxTokens,
          maxTokensMax,
        });
        if (next == null) break;
        maxTokens = next;
        passes += 1;
        assert.ok(
          passes <= 2,
          `did not settle: cap ${maxTokensMax} from ${start}`,
        );
      }
      assert.ok(
        passes <= 1,
        `cap ${maxTokensMax} from ${start} took ${passes} writes, expected at most 1`,
      );
      assert.equal(maxTokens, Math.min(start, maxTokensMax));
    }
  }
});

test("(e) it never fires for a non-external model", () => {
  // Local and GGUF models compute `maxTokensMax` from the context length instead, and
  // this effect must keep its hands off them entirely.
  for (const hasActiveExternalProvider of [true, false]) {
    for (const settingsHydrated of [true, false]) {
      assert.equal(
        resolveExternalMaxTokensClamp({
          settingsHydrated,
          hasActiveExternalProvider,
          isExternalModel: false,
          maxTokens: Number.MAX_SAFE_INTEGER,
          maxTokensMax: 4096,
        }),
        null,
        `${settingsHydrated} / ${hasActiveExternalProvider}`,
      );
    }
  }
});

test("the full guard truth table", () => {
  const rows: Array<[boolean, boolean, boolean, number | null]> = [
    // hydrated, hasProvider, isExternal -> expected (maxTokens 131072, cap 32768)
    [false, false, false, null],
    [false, false, true, null],
    [false, true, false, null],
    [false, true, true, null],
    [true, false, false, null],
    [true, false, true, null],
    [true, true, false, null],
    [true, true, true, 32768],
  ];
  for (const [
    settingsHydrated,
    hasActiveExternalProvider,
    isExternalModel,
    want,
  ] of rows) {
    assert.equal(
      resolveExternalMaxTokensClamp({
        settingsHydrated,
        hasActiveExternalProvider,
        isExternalModel,
        maxTokens: 131072,
        maxTokensMax: 32768,
      }),
      want,
      `${settingsHydrated}/${hasActiveExternalProvider}/${isExternalModel}`,
    );
  }
});

// ---------------------------------------------------------------------------
// Preset application (the panel's `applyPresetParamsWithinCurrentLimits`).
// ---------------------------------------------------------------------------

/** The panel's composition, reassembled from the same two pure pieces it uses. */
function applyPresetWithinLimits(
  current: typeof DEFAULT_INFERENCE_PARAMS,
  presetParams: typeof DEFAULT_INFERENCE_PARAMS,
  isExternalModel: boolean,
  maxTokensMax: number,
): typeof DEFAULT_INFERENCE_PARAMS {
  const nextParams = applyPresetParams(current, presetParams);
  if (!isExternalModel) return nextParams;
  return {
    ...nextParams,
    maxTokens: Math.min(nextParams.maxTokens, maxTokensMax),
  };
}

test("a preset above the active cap is clamped for display", () => {
  const current = { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 4096 };
  const preset = {
    ...DEFAULT_INFERENCE_PARAMS,
    maxTokens: 131072,
    temperature: 0.2,
  };
  const cap = getExternalMaxOutputTokens("custom", "my-model", 8192);

  const applied = applyPresetWithinLimits(current, preset, true, cap);
  assert.equal(applied.maxTokens, 8192);
  // Everything else the preset owns still lands unmodified.
  assert.equal(applied.temperature, 0.2);
});

test("applying a preset does not mutate the stored preset", () => {
  const preset = { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 131072 };
  const snapshot = structuredClone(preset);
  const current = { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 4096 };

  const applied = applyPresetWithinLimits(current, preset, true, 32768);

  assert.equal(applied.maxTokens, 32768);
  // The saved preset keeps its own number, so re-applying it against a connection
  // with a higher cap gives the user their full value back.
  assert.deepEqual(preset, snapshot);
  assert.equal(preset.maxTokens, 131072);
  assert.notEqual(applied, preset);
  assert.notEqual(applied, current);
  assert.equal(current.maxTokens, 4096);
});

test("the same preset applied under a higher cap comes back whole", () => {
  const preset = { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 131072 };
  const current = { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 4096 };

  const low = applyPresetWithinLimits(current, preset, true, 32768);
  assert.equal(low.maxTokens, 32768);

  const high = applyPresetWithinLimits(
    current,
    preset,
    true,
    getExternalMaxOutputTokens("custom", "m", 262144),
  );
  assert.equal(
    high.maxTokens,
    131072,
    "clamping is display-only, never destructive",
  );
});

test("a preset under the cap is applied untouched", () => {
  const preset = { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 4096 };
  const applied = applyPresetWithinLimits(
    { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 131072 },
    preset,
    true,
    32768,
  );
  assert.equal(applied.maxTokens, 4096);
});

test("a non-external model skips the preset clamp entirely", () => {
  const preset = { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 131072 };
  const applied = applyPresetWithinLimits(
    { ...DEFAULT_INFERENCE_PARAMS, maxTokens: 4096 },
    preset,
    false,
    32768,
  );
  assert.equal(applied.maxTokens, 131072);
});
