/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by the MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include "TextGeneration.h"

#include "Net.h"

#include <algorithm>
#include <stdexcept>

using namespace std;
namespace beednn {

vector<Index> generate_greedy(const Net& model,
	const vector<Index>& seedTokens,
	Index contextLength,
	Index maxNewTokens,
	Index paddingToken)
{
	if (contextLength <= 0)
		throw invalid_argument("Text generation context length must be positive");
	if (maxNewTokens < 0)
		throw invalid_argument("Text generation token count cannot be negative");
	if (paddingToken < 0)
		throw invalid_argument("Text generation padding token cannot be negative");

	vector<Index> generatedTokens = seedTokens;
	for (Index step = 0; step < maxNewTokens; step++)
	{
		MatrixFloat input(1, contextLength);
		const Index availableTokens = min(contextLength, (Index)generatedTokens.size());
		const Index paddingCount = contextLength - availableTokens;
		for (Index position = 0; position < paddingCount; position++)
			input(0, position) = (float)paddingToken;

		const Index firstContextToken = (Index)generatedTokens.size() - availableTokens;
		for (Index position = 0; position < availableTokens; position++)
			input(0, paddingCount + position) =
				(float)generatedTokens[(size_t)(firstContextToken + position)];

		MatrixFloat output;
		model.predict(input, output);
		if (output.rows() != 1 || output.cols() == 0)
			throw logic_error("Text generation model must return one non-empty prediction row");

		Index nextToken = 0;
		for (Index token = 1; token < output.cols(); token++)
		{
			if (output(0, token) > output(0, nextToken))
				nextToken = token;
		}
		generatedTokens.push_back(nextToken);
	}

	return generatedTokens;
}

}
