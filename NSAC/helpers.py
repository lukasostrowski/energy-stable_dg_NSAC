"""Module contains several auxiliary functions."""

import dolfin as df
import sys


def print_once(*args, **kwargs):
    """When running in mpi only print arguments only once."""
    if df.MPI.rank(df.MPI.comm_world) == 0:
        print(*args, **kwargs)
        sys.stdout.flush()


def tensor_jump(v, n):
    """
    DG jump operator for vector valued functions
    """
    return df.outer(v("+"), n("+")) + df.outer(v("-"), n("-"))


def print_constants(self, file=None):
    """
    Print the names and values of all df.Constant attributes.
    """
    for key in self.__dict__.keys():
        attribute = self.__dict__[key]
        if type(attribute) is type(df.Constant(0.0)):
            print_once(attribute.name() + " = " + str(attribute.values()), file=file)

    for key in self.__dict__["_EOS"].__dict__:
        attribute = self.__dict__["_EOS"].__dict__[key]
        if type(attribute) is type(df.Constant(0.0)):
            print_once(attribute.name() + " = " + str(attribute.values()), file=file)
