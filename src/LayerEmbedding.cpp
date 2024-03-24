/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include "LayerEmbedding.h"

#include "Initializers.h"

#include <cassert>
#include <cmath>
#include <stdexcept>

namespace beednn {

LayerEmbedding::LayerEmbedding(Index iVocabularySize, Index iEmbeddingSize)
	: Layer("Embedding"),
	_iVocabularySize(iVocabularySize),
	_iEmbeddingSize(iEmbeddingSize)
{
	if (_iVocabularySize <= 0 || _iEmbeddingSize <= 0)
		throw std::invalid_argument("Embedding vocabulary and embedding sizes must be positive");

	set_weight_initializer("GlorotUniform");
	init();
}

LayerEmbedding::~LayerEmbedding() = default;

Layer* LayerEmbedding::clone() const
{
	LayerEmbedding* layer = new LayerEmbedding(_iVocabularySize, _iEmbeddingSize);
	layer->_weight = _weight;
	return layer;
}

void LayerEmbedding::init()
{
	Initializers::compute(weight_initializer(), _weight, _iVocabularySize, _iEmbeddingSize);
	Layer::init();
}

void LayerEmbedding::forward(const MatrixFloat& mIn, MatrixFloat& mOut)
{
	assert(mIn.cols() > 0);
	mOut.resize(mIn.rows(), mIn.cols() * _iEmbeddingSize);

	for (Index sample = 0; sample < mIn.rows(); sample++)
	{
		for (Index position = 0; position < mIn.cols(); position++)
		{
			const float tokenValue = mIn(sample, position);
			if (tokenValue < 0.f || tokenValue >= (float)_iVocabularySize
				|| std::floor(tokenValue) != tokenValue)
				throw std::out_of_range("Embedding input contains an invalid token ID");

			const Index token = (Index)tokenValue;
			for (Index feature = 0; feature < _iEmbeddingSize; feature++)
				mOut(sample, position * _iEmbeddingSize + feature) = _weight(token, feature);
		}
	}
}

void LayerEmbedding::backpropagation(const MatrixFloat& mIn,
	const MatrixFloat& mGradientOut, MatrixFloat& mGradientIn)
{
	assert(mGradientOut.rows() == mIn.rows());
	assert(mGradientOut.cols() == mIn.cols() * _iEmbeddingSize);

	_gradientWeight.setZero(_iVocabularySize, _iEmbeddingSize);
	mGradientIn.setZero(mIn.rows(), mIn.cols());

	if (mIn.rows() == 0)
		return;

	for (Index sample = 0; sample < mIn.rows(); sample++)
	{
		for (Index position = 0; position < mIn.cols(); position++)
		{
			const float tokenValue = mIn(sample, position);
			if (tokenValue < 0.f || tokenValue >= (float)_iVocabularySize
				|| std::floor(tokenValue) != tokenValue)
				throw std::out_of_range("Embedding input contains an invalid token ID");

			const Index token = (Index)tokenValue;
			for (Index feature = 0; feature < _iEmbeddingSize; feature++)
				_gradientWeight(token, feature) +=
					mGradientOut(sample, position * _iEmbeddingSize + feature);
		}
	}

	_gradientWeight *= 1.f / (float)mIn.rows();
}

Index LayerEmbedding::vocabulary_size() const
{
	return _iVocabularySize;
}

Index LayerEmbedding::embedding_size() const
{
	return _iEmbeddingSize;
}

}
