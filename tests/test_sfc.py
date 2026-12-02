"""Vue, Svelte and Astro components (lynx/chunking.py `sfc_mask`): their
scripts read by the TS/JS grammars where they stand in the file, the
template and the styles left out, every line and byte offset the file's."""
from __future__ import annotations

from lynx import chunking

VUE = """<template>
  <div class="café">{{ total }} — ünïcode</div>
</template>

<script setup lang="ts">
import { ref } from "vue"

const count = ref(0)

function addItem(name: string): number {
  count.value += 1
  return count.value
}
</script>

<style scoped>
.café { color: red; }
</style>
"""

SVELTE = """<script>
  export let items = [];
  function remove(i) {
    items = items.filter((_, k) => k !== i);
  }
</script>

<ul>{#each items as it, i}<li on:click={() => remove(i)}>{it}</li>{/each}</ul>
"""

ASTRO = """---
import Layout from "../layouts/Layout.astro";
function title(page: string): string {
  return page.toUpperCase();
}
---
<Layout title={title("home")}><h1>Home</h1></Layout>
"""


def test_a_component_reads_as_its_script_with_the_file_s_own_offsets():
    data = VUE.encode("utf-8")
    masked = chunking.sfc_mask("Cart.vue", data)
    assert len(masked) == len(data) and masked.count(b"\n") == data.count(b"\n")
    start = data.index(b"function addItem")
    assert masked[start:start + 16] == b"function addItem", "the script stays where it stands"
    assert b"caf" not in masked and b"<template>" not in masked, "template and styles are blanks"
    assert chunking.sfc_mask("cart.ts", data) == data, "any other file as it is"


def test_the_language_of_a_component_is_the_language_of_its_script():
    assert chunking.language_for_path("Cart.vue", VUE) == "typescript"
    assert chunking.language_for_path("Cart.vue", "<script>\nexport default {}\n</script>") == "javascript"
    assert chunking.language_for_path("Cart.vue", '<script lang="tsx">x</script>') == "tsx"
    assert chunking.language_for_path("List.svelte", SVELTE) == "javascript"
    assert chunking.language_for_path("index.astro", ASTRO) == "typescript"
    assert {".vue", ".svelte", ".astro"} <= set(chunking.grammar_extensions())


def test_chunks_and_graph_nodes_of_a_component_sit_on_its_lines():
    from lynx.graph.extractor import extract_file
    chunks = chunking.chunk_file("C:/app/Cart.vue", VUE)
    add = next(c for c in chunks if c["symbol_name"].endswith("addItem"))
    assert add["start_line"] == 10 and add["chunker"] == "tree_sitter" and add["language"] == "typescript"
    assert all("<template>" not in c["text"] and "café" not in c["text"] for c in chunks)
    nodes = {n["label"]: n for n in extract_file("C:/app/Cart.vue", VUE)["nodes"]}
    assert nodes["addItem"]["start_line"] == 10
    svelte = {n["label"]: n["start_line"] for n in extract_file("C:/app/List.svelte", SVELTE)["nodes"]}
    assert svelte.get("remove") == 3
    astro = {n["label"]: n["start_line"] for n in extract_file("C:/site/index.astro", ASTRO)["nodes"]}
    assert astro.get("title") == 3


def test_comments_front_matter_and_a_bom_are_read_as_the_compilers_read_them():
    vue = b"<!-- <script>const fake = 1;</script> -->\n<script lang=\"ts\">export function real() {}</script>\n"
    masked = chunking.sfc_mask("A.vue", vue)
    assert b"real" in masked and b"fake" not in masked, "a commented-out block is no code"
    astro = "﻿---\nconst x = \"<script>\";\n---\n<div>hi</div>\n<script>const y = 2;</script>\n".encode("utf-8")
    masked = chunking.sfc_mask("P.astro", astro)
    assert b"const x" in masked and b"const y" in masked and b"<div>" not in masked
    front = b"---\nconst z = 1;\n---\n<script>const w = 2;</script>\n"
    assert b"const z" not in chunking.sfc_mask("B.svelte", front), "front matter is Astro's only"
