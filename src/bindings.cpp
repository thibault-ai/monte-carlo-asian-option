#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "monte_carlo.hpp"

namespace py = pybind11;

PYBIND11_MODULE(mc_engine, m) {
    m.doc() = "Monte Carlo engine for Asian option pricing (C++ backend)";

    // ── Params ────────────────────────────────────────────────────────────────
    py::class_<mc::Params>(m, "Params")
        .def(py::init<>())
        .def_readwrite("S0",    &mc::Params::S0)
        .def_readwrite("r",     &mc::Params::r)
        .def_readwrite("sigma", &mc::Params::sigma)
        .def_readwrite("T",     &mc::Params::T)
        .def_readwrite("dt",    &mc::Params::dt)
        .def_readwrite("n",     &mc::Params::n)
        .def_readwrite("K",     &mc::Params::K)
        .def_readwrite("seed",  &mc::Params::seed)
        .def("__repr__", [](const mc::Params& p) {
            return "<Params S0=" + std::to_string(p.S0)
                 + " r="     + std::to_string(p.r)
                 + " sigma=" + std::to_string(p.sigma)
                 + " K="     + std::to_string(p.K)
                 + " n="     + std::to_string(p.n) + ">";
        });

    // ── Result ────────────────────────────────────────────────────────────────
    py::class_<mc::Result>(m, "Result")
        .def_readonly("estimate",   &mc::Result::estimate)
        .def_readonly("half_width", &mc::Result::half_width)
        .def_readonly("variance",   &mc::Result::variance)
        .def_readonly("arithmetic_payoffs", &mc::Result::arithmetic_payoffs)
        .def_readonly("geometric_payoffs",  &mc::Result::geometric_payoffs)
        .def("__repr__", [](const mc::Result& r) {
            return "<Result estimate=" + std::to_string(r.estimate)
                 + " ±" + std::to_string(r.half_width) + ">";
        });

    // ── Estimators ────────────────────────────────────────────────────────────
    m.def("naive_mc",           &mc::naive_mc,
          "Naive Monte Carlo estimator for arithmetic Asian call",
          py::arg("params"));

    m.def("antithetic_mc",      &mc::antithetic_mc,
          "Antithetic variates estimator",
          py::arg("params"));

    m.def("control_variate_mc", &mc::control_variate_mc,
          "Control variate estimator (geometric Asian as control)",
          py::arg("params"));

    m.def("geometric_asian_price", &mc::geometric_asian_price,
          "Closed-form price of discrete geometric Asian call",
          py::arg("params"));
}
