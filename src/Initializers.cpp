/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include <cmath> // for sqrt
#include <stdexcept>
#include "Initializers.h"

// from https://www.tensorflow.org/api_docs/python/tf/keras/initializers
namespace beednn {

namespace {
void validate_initializer_sizes(Index iInputSize, Index iOutputSize)
{
    if (iInputSize <= 0 || iOutputSize <= 0)
        throw std::invalid_argument("Initializer dimensions must be positive");
}
}

///////////////////////////////////////////////////////////////////////////////
void Initializers::GlorotUniform(MatrixFloat &m,Index iInputSize,Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    //Xavier Glorot uniform
    float a =sqrtf(6.f/(iInputSize + iOutputSize));
    m.resize(iInputSize, iOutputSize);
    setRandomUniform(m);
    m*=a;
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::GlorotNormal(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    //Xavier Glorot normal
    float a = sqrtf(2.f / (iInputSize + iOutputSize));
    m.resize(iInputSize, iOutputSize);
    setRandomNormal(m,0.f,a);
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::HeUniform(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    //He uniform
    float a = sqrtf(6.f / iInputSize);
    m.resize(iInputSize, iOutputSize);
    setRandomUniform(m);
    m *= a;
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::HeNormal(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    //He Normal
    float a = sqrtf(2.f / (iInputSize ));
    m.resize(iInputSize, iOutputSize);
    setRandomNormal(m, 0.f, a);
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::LecunUniform(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    float a = sqrtf(3.f / iInputSize);
    m.resize(iInputSize, iOutputSize);
    setRandomUniform(m);
    m *= a;
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::LecunNormal(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    float a = sqrtf(1.f / (iInputSize));
    m.resize(iInputSize, iOutputSize);
    setRandomNormal(m, 0.f, a);
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::Orthogonal(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    const Index rows = std::max(iInputSize, iOutputSize);
    const Index cols = std::min(iInputSize, iOutputSize);
    MatrixFloat basis(rows, cols);
    std::normal_distribution<float> distribution(0.f, 1.f);

    for (Index col = 0; col < cols; ++col)
    {
        bool validVector = false;
        for (int attempt = 0; attempt < 10 && !validVector; ++attempt)
        {
            for (Index row = 0; row < rows; ++row)
                basis(row, col) = distribution(randomEngine());

            for (Index previous = 0; previous < col; ++previous)
            {
                float projection = 0.f;
                for (Index row = 0; row < rows; ++row)
                    projection += basis(row, col) * basis(row, previous);
                for (Index row = 0; row < rows; ++row)
                    basis(row, col) -= projection * basis(row, previous);
            }

            float normSquared = 0.f;
            for (Index row = 0; row < rows; ++row)
                normSquared += basis(row, col) * basis(row, col);
            if (normSquared > 1.e-12f)
            {
                float invNorm = 1.f / std::sqrt(normSquared);
                for (Index row = 0; row < rows; ++row)
                    basis(row, col) *= invNorm;
                validVector = true;
            }
        }
        if (!validVector)
            throw std::runtime_error("Unable to generate orthogonal initializer");
    }

    m.resize(iInputSize, iOutputSize);
    if (iInputSize >= iOutputSize)
    {
        for (Index row = 0; row < iInputSize; ++row)
            for (Index col = 0; col < iOutputSize; ++col)
                m(row, col) = basis(row, col);
    }
    else
    {
        for (Index row = 0; row < iInputSize; ++row)
            for (Index col = 0; col < iOutputSize; ++col)
                m(row, col) = basis(col, row);
    }
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::Uniform(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    m.resize(iInputSize, iOutputSize);
    setRandomUniform(m);
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::Normal(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    m.resize(iInputSize, iOutputSize);
    setRandomNormal(m, 0.f, 1.f);
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::TruncatedNormal(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    m.resize(iInputSize, iOutputSize);
    std::normal_distribution<float> distribution(0.f, 1.f);
    const float varianceCorrection = 1.f / 0.879625661f;
    for (Index i = 0; i < m.size(); ++i)
    {
        float sample;
        do
        {
            sample = distribution(randomEngine());
        } while (std::abs(sample) > 2.f);
        m(i) = sample * varianceCorrection;
    }
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::Zeros(MatrixFloat &m,Index iInputSize,Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    //Zero initialization, used mainly on biases
    m.setZero(iInputSize, iOutputSize);
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::Ones(MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);
    m.setOnes(iInputSize, iOutputSize);
}
///////////////////////////////////////////////////////////////////////////////
void Initializers::compute(const std::string& sInitializer, MatrixFloat& m, Index iInputSize, Index iOutputSize)
{
    validate_initializer_sizes(iInputSize, iOutputSize);

    if (sInitializer == "GlorotUniform")
        Initializers::GlorotUniform(m, iInputSize, iOutputSize);

    else if (sInitializer == "GlorotNormal")
        Initializers::GlorotNormal(m, iInputSize, iOutputSize);

    else if (sInitializer == "HeUniform")
        Initializers::HeUniform(m, iInputSize, iOutputSize);

    else if (sInitializer == "HeNormal")
        Initializers::HeNormal(m, iInputSize, iOutputSize);

    else if (sInitializer == "LecunUniform")
        Initializers::LecunUniform(m, iInputSize, iOutputSize);

    else if (sInitializer == "LecunNormal")
        Initializers::LecunNormal(m, iInputSize, iOutputSize);

    else if (sInitializer == "Orthogonal")
        Initializers::Orthogonal(m, iInputSize, iOutputSize);

    else if (sInitializer == "Uniform")
        Initializers::Uniform(m, iInputSize, iOutputSize);

    else if (sInitializer == "Normal")
        Initializers::Normal(m, iInputSize, iOutputSize);

    else if (sInitializer == "TruncatedNormal")
        Initializers::TruncatedNormal(m, iInputSize, iOutputSize);

    else if (sInitializer == "Zeros")
        Initializers::Zeros(m, iInputSize, iOutputSize);

    else if (sInitializer == "Ones")
        Initializers::Ones(m, iInputSize, iOutputSize);

    else
        throw std::invalid_argument("Unknown initializer: " + sInitializer);
}
///////////////////////////////////////////////////////////////////////////////
}