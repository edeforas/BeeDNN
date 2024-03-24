/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/
#pragma once

#include "Matrix.h"
#include "Optimizer.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace beednn {

class Loss;
class Net;

class GANTrain
{
public:
	using RealSampleGenerator = std::function<void(Index, MatrixFloat&)>;
	using IterationCallback = std::function<void(
		int, const MatrixFloat&, const MatrixFloat&, const MatrixFloat&)>;

	GANTrain();
	~GANTrain();

	void set_iterations(int iIterations);
	void set_batchsize(Index iBatchSize);
	void set_latent_size(Index iLatentSize);
	void set_loss(const std::string& sLoss);
	void set_optimizer(const std::string& sOptimizer);
	void set_generator_learningrate(float fLearningRate);
	void set_discriminator_learningrate(float fLearningRate);
	void set_report_interval(int iReportInterval);
	void set_iteration_callback(IterationCallback callback);

	void fit(Net& generator, Net& discriminator, const RealSampleGenerator& generateRealSamples);

private:
	void initialize_optimizers(Net& net, std::vector<std::unique_ptr<Optimizer>>& optimizers,
		float fLearningRate);
	void optimize(Net& net, std::vector<std::unique_ptr<Optimizer>>& optimizers);

	int _iIterations;
	Index _iBatchSize;
	Index _iLatentSize;
	int _iReportInterval;
	std::string _sLoss;
	std::string _sOptimizer;
	float _fGeneratorLearningRate;
	float _fDiscriminatorLearningRate;
	std::unique_ptr<Loss> _loss;
	IterationCallback _iterationCallback;
};

}
