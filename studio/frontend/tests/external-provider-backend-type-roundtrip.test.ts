// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

registerBundlerResolver();
const { store } = installLocalStorageFake();

const { loadExternalProviders, saveExternalProviders } = await import(
  "../src/features/chat/external-providers.ts"
);

const PROVIDERS_KEY = "unsloth_chat_external_providers";

function stage(entries: unknown[]): void {
  store.set(PROVIDERS_KEY, JSON.stringify(entries));
}

/** A record exactly as an install from before this feature wrote it. */
function legacyEntry(overrides: Record<string, unknown> = {}) {
  return {
    id: "prov-legacy",
    providerType: "custom",
    name: "My vLLM box",
    baseUrl: "https://box.internal/v1",
    models: ["qwen3-14b"],
    availableModels: ["qwen3-14b", "gpt-oss-20b"],
    createdAt: 1_700_000_000_000,
    updatedAt: 1_700_000_000_000,
    ...overrides,
  };
}

test("an entry written before this feature loads clean and gains no cap", () => {
  stage([legacyEntry()]);
  const [provider] = loadExternalProviders();

  assert.equal(provider.id, "prov-legacy");
  assert.equal(provider.providerType, "custom");
  // Neither field may be invented. `maxOutputTokens` undefined is what makes
  // `getExternalMaxOutputTokens` fall back to 32,768 instead of an arbitrary cap,
  // and `backendProviderType` undefined means "unknown", not "custom".
  assert.equal(provider.maxOutputTokens, undefined);
  assert.equal(provider.backendProviderType, undefined);
  assert.deepEqual(provider.models, ["qwen3-14b"]);
});

test("a legacy entry for every provider type survives without a cap", () => {
  const types = [
    "custom",
    "openai",
    "anthropic",
    "gemini",
    "deepseek",
    "openrouter",
    "vllm",
    "ollama",
    "llama_cpp",
  ];
  stage(types.map((t, i) => legacyEntry({ id: `p-${i}`, providerType: t })));
  const loaded = loadExternalProviders();

  assert.equal(loaded.length, types.length);
  for (const provider of loaded) {
    assert.equal(provider.maxOutputTokens, undefined, provider.providerType);
    assert.equal(
      provider.backendProviderType,
      undefined,
      provider.providerType,
    );
  }
});

test("backendProviderType round-trips through save and load", () => {
  const entry = {
    ...legacyEntry({ id: "prov-stored" }),
    backendProviderType: "openai",
    maxOutputTokens: 131072,
  };
  stage([entry]);

  const [loaded] = loadExternalProviders();
  assert.equal(loaded.backendProviderType, "openai");
  assert.equal(loaded.maxOutputTokens, 131072);

  saveExternalProviders([loaded]);
  const [reloaded] = loadExternalProviders();
  assert.equal(reloaded.backendProviderType, "openai");
  assert.equal(reloaded.maxOutputTokens, 131072);
  assert.deepEqual(reloaded, loaded);
});

test("a Custom row stored as `custom` round-trips both fields", () => {
  stage([
    {
      ...legacyEntry({ id: "prov-custom" }),
      backendProviderType: "custom",
      maxOutputTokens: 262144,
    },
  ]);
  const [loaded] = loadExternalProviders();
  assert.equal(loaded.backendProviderType, "custom");
  assert.equal(loaded.maxOutputTokens, 262144);
});

test("backendProviderType is trimmed, and blank or non-string becomes undefined", () => {
  const junk = [
    ["  openai  ", "openai"],
    ["", undefined],
    ["   ", undefined],
    [null, undefined],
    [undefined, undefined],
    [42, undefined],
    [true, undefined],
    [{ provider_type: "openai" }, undefined],
    [["openai"], undefined],
  ] as const;

  stage(
    junk.map(([raw], i) =>
      legacyEntry({ id: `junk-${i}`, backendProviderType: raw }),
    ),
  );
  const loaded = loadExternalProviders();

  assert.equal(loaded.length, junk.length);
  loaded.forEach((provider, i) => {
    assert.equal(
      provider.backendProviderType,
      junk[i][1],
      `entry ${i}: ${JSON.stringify(junk[i][0])}`,
    );
  });
});

test("a hand-corrupted maxOutputTokens is dropped rather than trusted", () => {
  const bad = ["384000", 65536.5, -1, 0, 63, null, true, 2 ** 53, 1e30];
  stage(bad.map((v, i) => legacyEntry({ id: `bad-${i}`, maxOutputTokens: v })));
  const loaded = loadExternalProviders();

  assert.equal(loaded.length, bad.length);
  for (const provider of loaded) {
    assert.equal(provider.maxOutputTokens, undefined);
  }
});

test("an override on a non-Custom row is dropped on read", () => {
  stage([
    legacyEntry({ id: "p1", providerType: "openai", maxOutputTokens: 131072 }),
    legacyEntry({ id: "p2", providerType: "vllm", maxOutputTokens: 131072 }),
    legacyEntry({ id: "p3", providerType: "ollama", maxOutputTokens: 131072 }),
    legacyEntry({
      id: "p4",
      providerType: "llama_cpp",
      maxOutputTokens: 131072,
    }),
    legacyEntry({
      id: "p5",
      providerType: "anthropic",
      maxOutputTokens: 131072,
    }),
  ]);
  for (const provider of loadExternalProviders()) {
    assert.equal(provider.maxOutputTokens, undefined, provider.providerType);
  }
});

test("a padded providerType is trimmed before the override is judged", () => {
  // The trim happens first, so " custom " keeps its override -- worth pinning,
  // because `normalizeCustomMaxOutputTokens` alone would reject the untrimmed value.
  stage([legacyEntry({ providerType: " custom ", maxOutputTokens: 131072 })]);
  const [loaded] = loadExternalProviders();
  assert.equal(loaded.providerType, "custom");
  assert.equal(loaded.maxOutputTokens, 131072);
});

test("structurally broken entries are skipped, not thrown on", () => {
  stage([
    null,
    "a string",
    42,
    [],
    {},
    { id: "no-type" },
    {
      id: "x",
      providerType: "custom",
      name: "n",
      baseUrl: "",
      models: "not-an-array",
    },
    { id: "ok", providerType: "custom", name: "Good", baseUrl: "", models: [] },
  ]);

  let providers: ReturnType<typeof loadExternalProviders> = [];
  assert.doesNotThrow(() => {
    providers = loadExternalProviders();
  });
  // Only the well-formed record survives; nothing above escapes as an exception.
  assert.deepEqual(
    providers.map((p) => p.id),
    ["ok"],
  );
});

test("a non-array availableModels loses the whole list, but never throws", () => {
  // Pre-existing, and NOT introduced by the max-output override: `normalizeProvider`
  // maps over `availableModels` without re-checking its shape, while
  // `loadExternalProviders` catches at the LIST level. So one corrupted record takes
  // every other connection down with it instead of being skipped like the malformed
  // records above. Pinned rather than fixed here so the blast radius is documented; a
  // fix is `Array.isArray(raw.availableModels) ? raw.availableModels : []`.
  stage([
    {
      id: "good",
      providerType: "custom",
      name: "Good",
      baseUrl: "",
      models: [],
    },
    {
      id: "bad",
      providerType: "custom",
      name: "Bad",
      baseUrl: "",
      models: [],
      availableModels: "gpt-oss-20b",
    },
  ]);

  let loaded: ReturnType<typeof loadExternalProviders> = [];
  assert.doesNotThrow(() => {
    loaded = loadExternalProviders();
  });
  assert.deepEqual(
    loaded.map((p) => p.id),
    [],
    "a corrupted availableModels currently discards the whole connection list",
  );
});

test("unparseable or non-array storage yields an empty list", () => {
  store.set(PROVIDERS_KEY, "{not json");
  assert.deepEqual(loadExternalProviders(), []);
  store.set(PROVIDERS_KEY, JSON.stringify({ id: "x" }));
  assert.deepEqual(loadExternalProviders(), []);
  store.delete(PROVIDERS_KEY);
  assert.deepEqual(loadExternalProviders(), []);
});
