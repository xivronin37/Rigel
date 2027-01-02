#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "tokenizer.h"

namespace py = pybind11;

PYBIND11_MODULE(rigel_cpp, m) {
    m.doc() = "Rigel C++ Tokenizer bindings";

    py::class_<Tokenizer>(m, "Tokenizer")
        .def(py::init<>())
        .def("encode",
        &Tokenizer::encode,
        py::arg("text"),
        py::arg("addBos") = true,
        py::arg("addEos") = false,
        py::call_guard<py::gil_scoped_release>()
        )
        .def("decode", [](const Tokenizer& self, const std::vector<int64_t>& tokens, bool skipSpecial) {
            return py::bytes(self.decode(tokens, skipSpecial));
        }, py::arg("tokens"), py::arg("skipSpecial") = true)
        .def("train", &Tokenizer::train,
        py::arg("documents"),
        py::arg("targetVocabSize") = Tokenizer::baseVocabSize)
        .def("save", &Tokenizer::save, py::arg("path"))
        .def("load", &Tokenizer::load, py::arg("path"))
        .def_readonly_static("byte_vocab_size", &Tokenizer::byteVocabSize)
        .def_readonly_static("base_vocab_size", &Tokenizer::baseVocabSize)
        .def_readonly_static("vocab_size", &Tokenizer::vocabSize)
        .def_readonly_static("bos_id", &Tokenizer::BOS)
        .def_readonly_static("eos_id", &Tokenizer::EOS)
        .def_readonly_static("pad_id", &Tokenizer::PAD);
}
