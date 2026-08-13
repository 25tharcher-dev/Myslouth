// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  LEGACY_CUSTOM_PROVIDER_TYPE,
  supportsCustomMaxOutputTokens,
  toExternalBackendProviderType,
} = await import("../src/features/chat/external-providers.ts");

function source(relativePath: string): string {
  return readFileSync(
    new URL(`../src/features/chat/${relativePath}`, import.meta.url),
    "utf8",
  );
}

// Two provider types are in play and they are NOT interchangeable.
//
//   UI type      -- what the connections dialog draws, from
//                   `resolveUiProviderTypeFromConfig`.
//   backend type -- what the server row actually holds.
//
// They diverge for a legacy connection saved as `openai` with a custom display name
// or base URL: the resolver reports it as "custom" so the user sees the Custom editor,
// but the server still rejects a max_output_tokens override on it. Gating on the UI
// type alone rendered the field on such a row and then failed every save with a 400
// about a field the user never touched -- because a blank input serialises as `null`,
// not as an omission, so the key went out on the wire regardless.

test("the four UI-type x stored-type combinations", () => {
  // UI Custom + stored Custom: a real generic Custom connection. The only yes.
  assert.equal(supportsCustomMaxOutputTokens("custom", "custom"), true);

  // UI Custom + stored openai: the legacy row the fix is about. The editor shows the
  // Custom form, but the server owns the contract and it says no.
  assert.equal(supportsCustomMaxOutputTokens("custom", "openai"), false);

  // UI openai + stored custom: the field is not drawn, so nothing may be sent.
  assert.equal(supportsCustomMaxOutputTokens("openai", "custom"), false);

  // UI openai + stored openai: a plain OpenAI connection.
  assert.equal(supportsCustomMaxOutputTokens("openai", "openai"), false);
});

test("an unknown stored type falls back to the outgoing mapping", () => {
  // No stored type means either a brand new connection with no server row yet, or an
  // entry synced before `backendProviderType` existed. Both fall back to what the
  // create call is about to send, so creating a Custom connection still sends the cap.
  assert.equal(toExternalBackendProviderType("custom"), "custom");
  for (const unknown of [undefined, null, ""]) {
    assert.equal(
      supportsCustomMaxOutputTokens("custom", unknown),
      true,
      `custom / ${JSON.stringify(unknown)}`,
    );
  }
  // A whitespace-only string is a non-empty string, so it is taken as a real (if
  // bogus) stored type rather than as unknown -- and a bogus type is not "custom".
  assert.equal(supportsCustomMaxOutputTokens("custom", "   "), false);
  // The same fallback on a non-Custom UI type still refuses.
  for (const unknown of [undefined, null, ""]) {
    assert.equal(supportsCustomMaxOutputTokens("openai", unknown), false);
    assert.equal(supportsCustomMaxOutputTokens("vllm", unknown), false);
  }
});

test("no UI type other than Custom opens the field", () => {
  const uiTypes = [
    "openai",
    "openai_codex",
    "anthropic",
    "gemini",
    "deepseek",
    "openrouter",
    "mistral",
    "groq",
    "xai",
    // The three Custom presets share the Custom editor shell but are stored under
    // their own backend types, which reject the override.
    "vllm",
    "ollama",
    "llama_cpp",
    "",
    "Custom",
    "CUSTOM",
    " custom",
    "custom ",
    null,
    undefined,
    "not-a-provider",
  ];
  for (const uiType of uiTypes) {
    for (const backendType of [
      undefined,
      null,
      "custom",
      "openai",
      "vllm",
      "",
    ]) {
      assert.equal(
        supportsCustomMaxOutputTokens(uiType, backendType),
        false,
        `${String(uiType)} / ${String(backendType)}`,
      );
    }
  }
});

test("every Custom preset's own backend type refuses the override", () => {
  for (const backendType of [
    "vllm",
    "ollama",
    "llama_cpp",
    "openai",
    "anthropic",
  ]) {
    assert.equal(
      supportsCustomMaxOutputTokens(LEGACY_CUSTOM_PROVIDER_TYPE, backendType),
      false,
      backendType,
    );
  }
});

test("the predicate is what gates the row and both payload sites", () => {
  const dialog = source("chat-providers-dialog.tsx");

  // Derived once, from the extracted predicate, with the stored type only consulted
  // while editing an existing connection.
  assert.match(
    dialog,
    /const supportsMaxOutputTokens = supportsCustomMaxOutputTokens\(\s*providerType,\s*editingProviderId \? editingBackendProviderType : null,\s*\)/,
  );

  // The form row.
  assert.match(dialog, /\{supportsMaxOutputTokens \? \(/);

  // Both payload sites -- create and update -- and nothing else may decide this.
  const payloadGates = dialog.match(
    /const maxOutputTokens = supportsMaxOutputTokens\s*\?\s*parseMaxOutputTokens\(maxOutputTokensDraft\)\s*:\s*undefined;/g,
  );
  assert.equal(payloadGates?.length, 2);

  // The pre-fix shape, gating on the UI type, must not come back at a payload site.
  assert.doesNotMatch(
    dialog,
    /const maxOutputTokens =\s*(?:existing\.)?providerType === LEGACY_CUSTOM_PROVIDER_TYPE/,
  );
  assert.doesNotMatch(
    dialog,
    /const maxOutputTokens = isGenericCustomProvider/,
  );
});

test("the stored type is captured on edit and cleared on every reset path", () => {
  const dialog = source("chat-providers-dialog.tsx");

  // Populated from the connection being edited.
  assert.match(
    dialog,
    /setEditingBackendProviderType\(provider\.backendProviderType \?\? null\)/,
  );
  // Cleared when the form resets and when the provider type is re-seeded, so a stale
  // "openai" from a previous edit cannot suppress the field on the next connection.
  const clears = dialog.match(/setEditingBackendProviderType\(null\)/g);
  assert.ok(
    (clears?.length ?? 0) >= 2,
    `expected the stored type to be cleared on reset and on re-seed, saw ${clears?.length ?? 0}`,
  );
});

test("create and update both record the type the server actually stored", () => {
  const dialog = source("chat-providers-dialog.tsx");
  // Without this the store keeps the UI type only, and reopening the connection in
  // the same session would fall back to "unknown" and offer the field again.
  assert.match(dialog, /backendProviderType: created\.provider_type/);
  assert.match(dialog, /backendProviderType: updated\.provider_type/);
});

test("the backend sync stamps the stored type on every entry", () => {
  const sync = source("sync-external-providers.ts");
  assert.match(sync, /backendProviderType: config\.provider_type/);
});

test("a blank input serialises as null, which is why the gate has to be right", () => {
  // `parseMaxOutputTokens("")` returns null, and providers-api sends the key for
  // anything that is not `undefined`. So an ungated blank field is an explicit
  // "clear the override" on the wire, not an omission.
  const dialog = source("chat-providers-dialog.tsx");
  assert.match(
    dialog,
    /function parseMaxOutputTokens\(input: string\): number \| null \{\s*const trimmed = input\.trim\(\);\s*if \(!trimmed\) return null;/,
  );
  const api = source("api/providers-api.ts");
  const sends = api.match(
    /\.\.\.\(payload\.maxOutputTokens === undefined\s*\?\s*\{\}\s*:\s*\{ max_output_tokens: payload\.maxOutputTokens \}\)/g,
  );
  assert.equal(
    sends?.length,
    2,
    "create and update both send on not-undefined",
  );
});
