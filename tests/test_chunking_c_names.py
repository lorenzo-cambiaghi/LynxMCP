"""C and C++ name a function inside its declarators, not in a `name` field:
a chunk takes that name (lynx/chunking.py `declared_name`), the one the graph
and the findings give, instead of the return type or "<anonymous>"."""
from __future__ import annotations

from lynx.chunking import chunk_file, chunk_revision

CPP = """namespace ns {
class A {
public:
  void m() {}
  A& operator=(const A& o) { return *this; }
  operator bool() const { return true; }
  operator int*() const { return 0; }
  template <typename T> T get() { return T(); }
};
}
MyType make_one(int x) { return MyType(); }
int *A::out_of_class(int a) { return 0; }
template <typename T> void Box<T>::method(T x) {}
template <typename T> struct Holder { T v; };
template <typename T> void later(T x);
int tag [[gnu::unused]] (int x) { return x; }
"""

C = """int add(int a, int b) { return a + b; }
static const char *name_of(int x) { return 0; }
void (*signal_like(int sig, void (*h)(int)))(int) { return h; }
"""


def _names(path, text):
    return [c["symbol_name"] for c in chunk_file(path, text) if c["symbol_kind"] != "module_header"]


def test_a_cpp_chunk_is_named_by_its_declarators_and_a_template_by_what_it_declares():
    assert _names("/src/mod.cpp", CPP) == [
        "ns.A", "ns.A.m", "ns.A.operator=", "ns.A.operator bool", "ns.A.operator int*", "ns.A.get",
        "make_one", "A.out_of_class", "Box.method", "Holder", "later", "tag"]


def test_a_c_chunk_is_named_through_pointers_and_function_pointers():
    assert _names("/src/mod.c", C) == ["add", "name_of", "signal_like"]


def test_c_and_cpp_have_a_chunk_revision_and_the_other_languages_none():
    assert {e: chunk_revision(e) for e in (".c", ".h", ".cpp", ".HPP", ".py", ".cs", ".md")} == {
        ".c": "@2", ".h": "@2", ".cpp": "@2", ".HPP": "@2", ".py": "", ".cs": "", ".md": ""}
