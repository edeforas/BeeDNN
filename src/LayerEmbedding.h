/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/
#pragma once

#include "Layer.h"

namespace beednn {

class LayerEmbedding : public Layer
{
public:
	// Each input row is a sequence of integer token IDs; its output concatenates
	// the corresponding embedding vectors.
	LayerEmbedding(Index iVocabularySize, Index iEmbeddingSize);
	~LayerEmbedding() override;

	Layer* clone() const override;
	void init() override;
	void forward(const MatrixFloat& mIn, MatrixFloat& mOut) override;
	void backpropagation(const MatrixFloat& mIn, const MatrixFloat& mGradientOut,
		MatrixFloat& mGradientIn) override;

	Index vocabulary_size() const;
	Index embedding_size() const;

private:
	Index _iVocabularySize;
	Index _iEmbeddingSize;
};

}
