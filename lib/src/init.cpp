#include "pybind11/pybind11.h"

void init_dense_matrix(pybind11::module&);
void init_compressed_sparse_matrix(pybind11::module&);
void init_fragmented_sparse_matrix(pybind11::module&);
void init_delayed_binary_isometric_operation(pybind11::module&);
void init_delayed_bind(pybind11::module&);
void init_delayed_subset(pybind11::module&);
void init_delayed_transpose(pybind11::module&);
void init_delayed_unary_isometric_operation_simple(pybind11::module&);
void init_delayed_unary_isometric_operation_with_args(pybind11::module&);
void init_unknown_matrix(pybind11::module&);

void init_tatami_utils(pybind11::module&);
void init_tatami_extract(pybind11::module&);
void init_tatami_stats(pybind11::module&);
void init_tatami_multiply(pybind11::module&);

PYBIND11_MODULE(_lib_mattress, m, pybind11::mod_gil_not_used()) {
    init_dense_matrix(m);
    init_compressed_sparse_matrix(m);
    init_fragmented_sparse_matrix(m);
    init_delayed_binary_isometric_operation(m);
    init_delayed_bind(m);
    init_delayed_subset(m);
    init_delayed_transpose(m);
    init_delayed_unary_isometric_operation_simple(m);
    init_delayed_unary_isometric_operation_with_args(m);
    init_unknown_matrix(m);

    init_tatami_utils(m);
    init_tatami_stats(m);
    init_tatami_multiply(m);
    init_tatami_extract(m);
}
