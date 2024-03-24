/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/
#pragma once

#include "Matrix.h"

#include <vector>

namespace beednn {

class Net;

// Returns the seed tokens followed by maxNewTokens greedily selected tokens.
std::vector<Index> generate_greedy(const Net& model,
	const std::vector<Index>& seedTokens,
	Index contextLength,
	Index maxNewTokens,
	Index paddingToken = 0);

}
