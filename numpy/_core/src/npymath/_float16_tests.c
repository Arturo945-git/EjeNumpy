#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#include "numpy/arrayobject.h"
#include "numpy/npy_common.h"
#include "common.h"  /* for error_converting */
#include "numpy/float16.h"

static PyObject *
float16tests_float16_to_float(PyObject *NPY_UNUSED(self), PyObject *args)
{
    unsigned int hbits;
    if (!PyArg_ParseTuple(args, "I", &hbits)) {
        return NULL;
    }

    npy_half h = (npy_half)(npy_uint16)hbits;
    float f = npy_float16_to_float(h);
    return PyFloat_FromDouble((double)f);
}

/* float16_to_double(h: int) -> float (Python float, double precision) */
static PyObject *
float16tests_float16_to_double(PyObject *NPY_UNUSED(self), PyObject *args)
{
    unsigned int hbits;
    if (!PyArg_ParseTuple(args, "I", &hbits)) {
        return NULL;
    }

    npy_half h = (npy_half)(npy_uint16)hbits;
    double d = npy_float16_to_double(h);
    return PyFloat_FromDouble(d);
}

/* double_to_half(d: float) -> int (half bits) */
static PyObject *
float16tests_double_to_float16(PyObject *NPY_UNUSED(self), PyObject *args)
{
    double d;
    if (!PyArg_ParseTuple(args, "d", &d)) {
        return NULL;
    }
    npy_half h = npy_double_to_float16(d);
    return PyLong_FromUnsignedLong((unsigned long)(npy_uint16)h);
}

static PyObject *
float16tests_float_to_float16(PyObject *NPY_UNUSED(self), PyObject *args)
{
    double f;
    if (!PyArg_ParseTuple(args, "d", &f)) {
        return NULL;
    }

    npy_half h = npy_float_to_float16((float)f);
    return PyLong_FromUnsignedLong((unsigned long)(npy_uint16)h);
}

static PyMethodDef float16_tests_methods[] = {
    {"float16_to_float", float16tests_float16_to_float, METH_VARARGS,
     "Convert float16 to float32"},
    {"float16_to_double", float16tests_float16_to_double,METH_VARARGS,
    "Convert float16 to double (Python float, double precision) ."},
    {"double_to_float16", float16tests_double_to_float16, METH_VARARGS,
     "Convert float64 (Python float) to float16 bits (uint16)."},
    {"float_to_float16", float16tests_float_to_float16, METH_VARARGS,
     "Convert float32 (Python float) to float16 bits (uint16)."},
    {NULL, NULL, 0, NULL}  /* sentinel */
};

static int
float16tests_exec(PyObject *m)
{
    Py_INCREF(m);
    if (PyModule_AddObject(m, "float16", m) < 0) {
        Py_DECREF(m);
        return -1;
    }

    return 0;
}

static PyModuleDef_Slot float16tests_slots[] = {
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {Py_mod_exec, float16tests_exec},
    {0, NULL}
};

static struct PyModuleDef float16tests_moduledef = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_float16_tests",
    .m_doc = "Internal float16 helper functions for testing.",
    .m_size = 0,  /* multi-phase */
    .m_methods = float16_tests_methods,
    .m_slots = float16tests_slots,
};

PyMODINIT_FUNC
PyInit__float16_tests(void)
{
    return PyModuleDef_Init(&float16tests_moduledef);
}
