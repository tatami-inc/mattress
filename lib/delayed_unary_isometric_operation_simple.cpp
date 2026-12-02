#include "mattress.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"

#include "tatami/tatami.hpp"

#include <string>
#include <cstdint>

std::uintptr_t initialize_delayed_unary_isometric_operation_simple(std::uintptr_t ptr, const std::string& op) {
    std::shared_ptr<tatami::DelayedUnaryIsometricOperationHelper<mattress::Value, mattress::Value, mattress::Index> > opptr;

    if (op == "abs") {
        opptr.reset(new tatami::DelayedUnaryIsometricAbsHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "sign") {
        opptr.reset(new tatami::DelayedUnaryIsometricSignHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "log") {
        opptr.reset(new tatami::DelayedUnaryIsometricLogHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "log2") {
        opptr.reset(new tatami::DelayedUnaryIsometricLog2Helper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "log10") {
        opptr.reset(new tatami::DelayedUnaryIsometricLog10Helper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "log1p") {
        opptr.reset(new tatami::DelayedUnaryIsometricLog1pHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "sqrt") {
        opptr.reset(new tatami::DelayedUnaryIsometricSqrtHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "ceil") {
        opptr.reset(new tatami::DelayedUnaryIsometricCeilingHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "floor") {
        opptr.reset(new tatami::DelayedUnaryIsometricFloorHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "trunc") {
        opptr.reset(new tatami::DelayedUnaryIsometricTruncHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "round") {
        opptr.reset(new tatami::DelayedUnaryIsometricRoundHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "exp") {
        opptr.reset(new tatami::DelayedUnaryIsometricExpHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "expm1") {
        opptr.reset(new tatami::DelayedUnaryIsometricExpm1Helper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "cos") {
        opptr.reset(new tatami::DelayedUnaryIsometricCosHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "sin") {
        opptr.reset(new tatami::DelayedUnaryIsometricSinHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "tan") {
        opptr.reset(new tatami::DelayedUnaryIsometricTanHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "cosh") {
        opptr.reset(new tatami::DelayedUnaryIsometricCoshHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "sinh") {
        opptr.reset(new tatami::DelayedUnaryIsometricSinhHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "tanh") {
        opptr.reset(new tatami::DelayedUnaryIsometricTanhHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "arccos") {
        opptr.reset(new tatami::DelayedUnaryIsometricAcosHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "arcsin") {
        opptr.reset(new tatami::DelayedUnaryIsometricAsinHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "arctan") {
        opptr.reset(new tatami::DelayedUnaryIsometricAtanHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else if (op == "arccosh") {
        opptr.reset(new tatami::DelayedUnaryIsometricAcoshHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "arcsinh") {
        opptr.reset(new tatami::DelayedUnaryIsometricAsinhHelper<mattress::Value, mattress::Value, mattress::Index>);
    } else if (op == "arctanh") {
        opptr.reset(new tatami::DelayedUnaryIsometricAtanhHelper<mattress::Value, mattress::Value, mattress::Index>);

    } else {
        throw std::runtime_error("unknown binary isometric operation '" + op + "'");
    }

    auto bound = mattress::cast(ptr);
    auto tmp = std::make_unique<mattress::BoundMatrix>();
    tmp->ptr.reset(
        new tatami::DelayedUnaryIsometricOperation<mattress::Value, mattress::Value, mattress::Index>(
            bound->ptr,
            std::move(opptr)
        )
    );
    tmp->original = bound->original;
    return mattress::cast(tmp.release());
}

void init_delayed_unary_isometric_operation_simple(pybind11::module& m) {
    m.def("initialize_delayed_unary_isometric_operation_simple", &initialize_delayed_unary_isometric_operation_simple);
}
