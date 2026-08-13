// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  CUSTOM_MAX_OUTPUT_TOKENS_MIN,
  LEGACY_CUSTOM_PROVIDER_TYPE,
  normalizeCustomMaxOutputTokens,
} = await import("../src/features/chat/external-providers.ts");

const { EXTERNAL_MAX_OUTPUT_TOKENS, getExternalMaxOutputTokens } = await import(
  "../src/features/chat/provider-capabilities.ts"
);

// The per-connection Max Tokens override is the one number in a connection record that
// a user types by hand and that Studio then sends upstream verbatim. It also has to
// survive being read back out of a localStorage blob written by an older install --
// or by a user editing that blob -- so every gate here is about a value that was never
// validated on the way in.

const JUNK_VALUES: Array<[label: string, value: unknown]> = [
  // A stringified number is the single most likely shape to find in an old record:
  // the dialog's input is a text field, and a stray JSON round trip through a form
  // serialiser keeps it a string. `Number.isSafeInteger("384000")` is false, so it
  // must be rejected rather than coerced.
  ["string '384000'", "384000"],
  ["string '65536'", "65536"],
  ["empty string", ""],
  ["float", 65536.5],
  ["float just above the floor", 64.5],
  ["negative", -1],
  ["negative large", -131072],
  ["zero", 0],
  ["one below the floor", CUSTOM_MAX_OUTPUT_TOKENS_MIN - 1],
  ["NaN", Number.NaN],
  ["Infinity", Number.POSITIVE_INFINITY],
  ["-Infinity", Number.NEGATIVE_INFINITY],
  ["null", null],
  ["undefined", undefined],
  ["bigint-ish huge number", 1e30],
  // 2**53 is the first integer that is no longer safe: it round-trips as itself but
  // 2**53 + 1 does not, so arithmetic on it silently loses the last digit.
  ["2**53", 2 ** 53],
  ["boolean true", true],
  ["object", { value: 131072 }],
  ["array", [131072]],
  ["bigint", 131072n],
];

const ACCEPTED_VALUES: Array<[label: string, value: number]> = [
  ["exactly the floor", CUSTOM_MAX_OUTPUT_TOKENS_MIN],
  ["below the 32,768 fallback", 8192],
  ["exactly the 32,768 fallback", EXTERNAL_MAX_OUTPUT_TOKENS],
  ["one above the fallback", EXTERNAL_MAX_OUTPUT_TOKENS + 1],
  ["a common large cap", 131072],
  ["past Studio's context-length convention", 1048577],
  ["2**53 - 1", Number.MAX_SAFE_INTEGER],
];

test("the override floor is 64 and 63 is the last rejected integer", () => {
  assert.equal(CUSTOM_MAX_OUTPUT_TOKENS_MIN, 64);
  assert.equal(normalizeCustomMaxOutputTokens("custom", 63), undefined);
  assert.equal(normalizeCustomMaxOutputTokens("custom", 64), 64);
});

test("normalizeCustomMaxOutputTokens rejects every junk shape on a Custom row", () => {
  for (const [label, value] of JUNK_VALUES) {
    assert.equal(
      normalizeCustomMaxOutputTokens(LEGACY_CUSTOM_PROVIDER_TYPE, value),
      undefined,
      label,
    );
  }
});

test("normalizeCustomMaxOutputTokens passes safe integers at or above the floor", () => {
  for (const [label, value] of ACCEPTED_VALUES) {
    assert.equal(
      normalizeCustomMaxOutputTokens(LEGACY_CUSTOM_PROVIDER_TYPE, value),
      value,
      label,
    );
  }
});

test("2**53 - 1 is accepted and 2**53 is not", () => {
  assert.equal(
    normalizeCustomMaxOutputTokens("custom", Number.MAX_SAFE_INTEGER),
    Number.MAX_SAFE_INTEGER,
  );
  assert.equal(normalizeCustomMaxOutputTokens("custom", 2 ** 53), undefined);
  assert.equal(
    normalizeCustomMaxOutputTokens("custom", Number.MAX_SAFE_INTEGER + 1),
    undefined,
  );
});

// Every non-Custom type, including the three Custom PRESETS. A preset row is stored
// under its own backend type (vllm / ollama / llama_cpp) and the backend rejects an
// override on all of them, so a value that somehow reached one of their records must
// be dropped on read rather than sent back up.
const NON_CUSTOM_PROVIDER_TYPES = [
  "openai",
  "openai_codex",
  "anthropic",
  "gemini",
  "deepseek",
  "openrouter",
  "mistral",
  "groq",
  "xai",
  "vllm",
  "ollama",
  "llama_cpp",
  "",
  null,
  undefined,
  "Custom",
  "CUSTOM",
  " custom",
  "custom ",
  "not-a-provider",
];

test("a non-Custom provider type never keeps an override, valid or junk", () => {
  for (const providerType of NON_CUSTOM_PROVIDER_TYPES) {
    for (const [label, value] of [...JUNK_VALUES, ...ACCEPTED_VALUES]) {
      assert.equal(
        normalizeCustomMaxOutputTokens(providerType, value),
        undefined,
        `${String(providerType)} / ${label}`,
      );
    }
  }
});

// ---------------------------------------------------------------------------
// getExternalMaxOutputTokens: the documented per-provider caps must not move.
// ---------------------------------------------------------------------------

// Machine-produced from `getExternalMaxOutputTokens` at 6d4a9ff4b, the commit before
// this feature, by evaluating the pre-change implementation over this grid. A change
// to any number here means a named provider's cap moved, which this feature is not
// allowed to do -- the override is Custom-only.
const BASELINE_CAPS: Array<
  [providerType: string, modelId: string, cap: number]
> = [
  ["openai", "gpt-5.6-sol", 128000],
  ["openai", "gpt-5.5-pro", 128000],
  ["openai", "gpt-5.5", 128000],
  ["openai", "gpt-5.4-pro", 65536],
  ["openai", "gpt-5.4", 65536],
  ["openai", "gpt-5.3", 16384],
  ["openai", "gpt-4o", 32768],
  ["openai_codex", "gpt-5.6-sol", 128000],
  ["openai_codex", "gpt-5.3-codex-spark", 128000],
  ["openai_codex", "unknown-model", 128000],
  ["anthropic", "claude-opus-5", 128000],
  ["anthropic", "claude-sonnet-5", 128000],
  ["anthropic", "claude-fable-5", 128000],
  ["anthropic", "claude-mythos-5", 128000],
  ["anthropic", "claude-opus-4-8", 128000],
  ["anthropic", "claude-opus-4-7", 128000],
  ["anthropic", "claude-opus-4-6", 64000],
  ["anthropic", "claude-sonnet-4-6", 64000],
  ["anthropic", "claude-opus-4-5", 64000],
  ["anthropic", "claude-sonnet-4-5", 64000],
  ["anthropic", "claude-haiku-4-5", 64000],
  ["anthropic", "claude-haiku-3-5", 32768],
  ["gemini", "gemini-3", 65536],
  ["gemini", "gemini-3.6-flash", 65536],
  ["gemini", "gemini-3.1-pro-preview", 65536],
  ["gemini", "gemini-pro", 65536],
  ["gemini", "gemini-flash", 65536],
  ["gemini", "gemini-2.5-pro", 32768],
  ["deepseek", "deepseek-chat", 384000],
  ["deepseek", "deepseek-reasoner", 384000],
  ["openrouter", "openai/gpt-5.6-sol", 128000],
  ["openrouter", "anthropic/claude-opus-5", 128000],
  ["openrouter", "google/gemini-3-pro", 65536],
  ["openrouter", "deepseek/deepseek-chat", 384000],
  ["openrouter", "meta-llama/llama-4", 32768],
  ["openrouter", "gpt-5.6-sol", 32768],
  ["mistral", "mistral-large", 32768],
  ["groq", "llama-4", 32768],
  ["xai", "grok-5", 32768],
  ["vllm", "gpt-5.6-sol", 32768],
  ["ollama", "claude-opus-5", 32768],
  ["llama_cpp", "gemini-3", 32768],
  ["not-a-provider", "gpt-5.6-sol", 32768],
];

// Anything a Custom row's override field could hold after a bad write.
const OVERRIDE_PROBES = [
  undefined,
  null,
  64,
  8192,
  32768,
  32769,
  131072,
  1048577,
  Number.MAX_SAFE_INTEGER,
  63,
  0,
  -1,
  Number.NaN,
  Number.POSITIVE_INFINITY,
  65536.5,
  Number.MAX_SAFE_INTEGER + 1,
  "384000",
] as const;

test("named-provider caps match the pre-feature baseline exactly", () => {
  for (const [providerType, modelId, cap] of BASELINE_CAPS) {
    assert.equal(
      getExternalMaxOutputTokens(providerType, modelId),
      cap,
      `${providerType} / ${modelId}`,
    );
  }
});

test("no override of any shape can move a named provider's cap", () => {
  for (const [providerType, modelId, cap] of BASELINE_CAPS) {
    for (const override of OVERRIDE_PROBES) {
      assert.equal(
        getExternalMaxOutputTokens(providerType, modelId, override as never),
        cap,
        `${providerType} / ${modelId} / override ${String(override)}`,
      );
    }
  }
});

test("a missing provider type or model id still yields the 32,768 fallback", () => {
  for (const providerType of [null, undefined, ""]) {
    for (const modelId of ["gpt-5.6-sol", null, undefined, "", "   "]) {
      assert.equal(
        getExternalMaxOutputTokens(providerType, modelId),
        EXTERNAL_MAX_OUTPUT_TOKENS,
        `${String(providerType)} / ${String(modelId)}`,
      );
    }
  }
  // openai_codex short-circuits to 128k, but only once a model id exists: the
  // `!modelId` guard runs first, and that ordering predates this feature.
  assert.equal(
    getExternalMaxOutputTokens("openai_codex", null),
    EXTERNAL_MAX_OUTPUT_TOKENS,
  );
  assert.equal(
    getExternalMaxOutputTokens("openai_codex", ""),
    EXTERNAL_MAX_OUTPUT_TOKENS,
  );
});

test("a Custom connection honours a valid override and ignores the model id", () => {
  for (const modelId of [
    "gpt-5.6-sol",
    "claude-opus-5",
    "deepseek-chat",
    "gemini-3",
    "",
    null,
    undefined,
  ]) {
    assert.equal(
      getExternalMaxOutputTokens("custom", modelId, 131072),
      131072,
      String(modelId),
    );
    // No override at all: the conservative fallback, never a borrowed hosted cap.
    assert.equal(
      getExternalMaxOutputTokens("custom", modelId),
      EXTERNAL_MAX_OUTPUT_TOKENS,
      String(modelId),
    );
  }
});

test("a Custom override is taken verbatim at, below and above the fallback", () => {
  assert.equal(getExternalMaxOutputTokens("custom", "m", 64), 64);
  assert.equal(getExternalMaxOutputTokens("custom", "m", 8192), 8192);
  assert.equal(getExternalMaxOutputTokens("custom", "m", 32768), 32768);
  assert.equal(getExternalMaxOutputTokens("custom", "m", 32769), 32769);
  assert.equal(
    getExternalMaxOutputTokens("custom", "m", Number.MAX_SAFE_INTEGER),
    Number.MAX_SAFE_INTEGER,
  );
});

test("an invalid Custom override fails closed to 32,768 rather than upward", () => {
  for (const [label, value] of JUNK_VALUES) {
    assert.equal(
      getExternalMaxOutputTokens("custom", "m", value as never),
      EXTERNAL_MAX_OUTPUT_TOKENS,
      label,
    );
  }
});
