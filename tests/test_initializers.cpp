#include <cmath>
#include <iostream>
#include <stdexcept>

#include "Initializers.h"
#include "LayerConvolution2D.h"

using namespace std;
using namespace beednn;

void test(bool condition, const char* message)
{
    if (!condition)
    {
        cout << "Test failed: " << message << endl;
        exit(-1);
    }
}

float dot(const MatrixFloat& a, Index colA, const MatrixFloat& b, Index colB)
{
    float result = 0.f;
    for (Index row = 0; row < a.rows(); ++row)
        result += a(row, colA) * b(row, colB);
    return result;
}

int main()
{
    MatrixFloat first, second;
    setRandomSeed(1234);
    Initializers::compute("GlorotUniform", first, 32, 16);
    setRandomSeed(1234);
    Initializers::compute("GlorotUniform", second, 32, 16);
    test(first.rows() == 32 && first.cols() == 16,
        "initializer should create the requested shape");
    for (Index i = 0; i < first.size(); ++i)
        test(first(i) == second(i), "setRandomSeed should reproduce initializers");

    MatrixFloat tall;
    Initializers::compute("Orthogonal", tall, 5, 3);
    for (Index colA = 0; colA < tall.cols(); ++colA)
        for (Index colB = 0; colB < tall.cols(); ++colB)
            test(fabs(dot(tall, colA, tall, colB) - (colA == colB ? 1.f : 0.f)) < 1.e-5f,
                "orthogonal initializer should have orthonormal columns");

    MatrixFloat wide;
    Initializers::compute("Orthogonal", wide, 3, 5);
    for (Index rowA = 0; rowA < wide.rows(); ++rowA)
        for (Index rowB = 0; rowB < wide.rows(); ++rowB)
        {
            float rowDot = 0.f;
            for (Index col = 0; col < wide.cols(); ++col)
                rowDot += wide(rowA, col) * wide(rowB, col);
            test(fabs(rowDot - (rowA == rowB ? 1.f : 0.f)) < 1.e-5f,
                "wide orthogonal initializer should have orthonormal rows");
        }

    MatrixFloat genericMatrix;
    genericMatrix.resize(4, 3);
    setRandomNormal(genericMatrix, 0.f, 1.f);
    orthogonalizeColumns(genericMatrix);
    for (Index colA = 0; colA < genericMatrix.cols(); ++colA)
        for (Index colB = 0; colB < genericMatrix.cols(); ++colB)
            test(fabs(dot(genericMatrix, colA, genericMatrix, colB) -
                (colA == colB ? 1.f : 0.f)) < 1.e-5f,
                "matrix orthogonalization helper should produce orthonormal columns");

    MatrixFloat truncated;
    setRandomSeed(4321);
    Initializers::compute("TruncatedNormal", truncated, 1, 20000);
    float mean = 0.f;
    float variance = 0.f;
    for (Index i = 0; i < truncated.size(); ++i)
    {
        mean += truncated(i);
        variance += truncated(i) * truncated(i);
        test(fabs(truncated(i)) <= 2.f / 0.879625661f,
            "truncated normal values should respect the two-sigma cutoff");
    }
    mean /= truncated.size();
    variance /= truncated.size();
    test(fabs(mean) < 0.03f, "truncated normal should have a near-zero mean");
    test(fabs(variance - 1.f) < 0.05f,
        "truncated normal should preserve approximately unit variance");

    bool unknownInitializerRejected = false;
    try
    {
        Initializers::compute("NotAnInitializer", first, 2, 2);
    }
    catch (const invalid_argument&)
    {
        unknownInitializerRejected = true;
    }
    test(unknownInitializerRejected, "unknown initializer should throw");

    bool invalidSizeRejected = false;
    try
    {
        Initializers::compute("GlorotUniform", first, 0, 2);
    }
    catch (const invalid_argument&)
    {
        invalidSizeRejected = true;
    }
    test(invalidSizeRejected, "invalid initializer dimensions should throw");

    setRandomSeed(9876);
    LayerConvolution2D convolution(128, 128, 32, 3, 3, 32);
    const MatrixFloat& weights = *convolution.weights()[0];
    float meanSquare = 0.f;
    for (Index i = 0; i < weights.size(); ++i)
        meanSquare += weights(i) * weights(i);
    meanSquare /= weights.size();
    test(meanSquare > 0.0025f && meanSquare < 0.0045f,
        "convolution Xavier variance should use kernel and channel fan sizes");

    cout << "Initializer tests passed." << endl;
    return 0;
}
