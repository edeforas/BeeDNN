/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include "GANTrain.h"

#include "Layer.h"
#include "Loss.h"
#include "Net.h"

#include <stdexcept>
#include <vector>

using namespace std;
namespace beednn {

namespace {

struct TrainModeReset
{
	Net& generator;
	Net& discriminator;

	~TrainModeReset()
	{
		generator.set_train_mode(false);
		discriminator.set_train_mode(false);
	}
};

void forward(Net& net, const MatrixFloat& input, vector<MatrixFloat>& outputs)
{
	outputs.assign(net.size() + 1, MatrixFloat());
	outputs[0] = input;
	for (size_t i = 0; i < net.size(); i++)
		net.layer(i).forward(outputs[i], outputs[i + 1]);
}

void backward(Net& net, const vector<MatrixFloat>& inputs,
	const MatrixFloat& outputGradient, vector<MatrixFloat>& inputGradients)
{
	inputGradients.assign(net.size() + 1, MatrixFloat());
	inputGradients[net.size()] = outputGradient;
	for (int i = (int)net.size() - 1; i >= 0; i--)
		net.layer(i).backpropagation(inputs[i], inputGradients[i + 1], inputGradients[i]);
}

}

void GANTrain::initialize_optimizers(Net& net,
	vector<unique_ptr<Optimizer>>& optimizers, float fLearningRate)
{
	vector<unique_ptr<Optimizer>> initializedOptimizers;
	for (size_t i = 0; i < net.size(); i++)
	{
		Layer& layer = net.layer(i);
		const size_t parameterCount = layer.weights().size() + layer.biases().size();
		for (size_t j = 0; j < parameterCount; j++)
		{
			unique_ptr<Optimizer> optimizer(create_optimizer(_sOptimizer));
			if (!optimizer)
				throw invalid_argument("Unknown optimizer: " + _sOptimizer);
			optimizer->set_params(fLearningRate);
			initializedOptimizers.push_back(std::move(optimizer));
		}
	}
	optimizers.swap(initializedOptimizers);
}

void GANTrain::optimize(Net& net, vector<unique_ptr<Optimizer>>& optimizers)
{
	size_t parameterCount = 0;
	for (size_t i = 0; i < net.size(); i++)
	{
		Layer& layer = net.layer(i);
		parameterCount += layer.weights().size() + layer.biases().size();
	}
	if (parameterCount != optimizers.size())
		throw logic_error("GAN optimizer state does not match the model parameters");

	size_t optimizerIndex = 0;
	for (size_t i = 0; i < net.size(); i++)
	{
		Layer& layer = net.layer(i);
		vector<MatrixFloat*> weights = layer.weights();
		vector<MatrixFloat*> weightGradients = layer.gradient_weights();
		for (size_t j = 0; j < weights.size(); j++)
			optimizers[optimizerIndex++]->optimize(*weights[j], *weightGradients[j]);

		vector<MatrixFloat*> biases = layer.biases();
		vector<MatrixFloat*> biasGradients = layer.gradient_biases();
		for (size_t j = 0; j < biases.size(); j++)
			optimizers[optimizerIndex++]->optimize(*biases[j], *biasGradients[j]);
	}
}

GANTrain::GANTrain()
	: _iIterations(3000),
	_iBatchSize(128),
	_iLatentSize(1),
	_iReportInterval(0),
	_sLoss("NonSaturatingBCE"),
	_sOptimizer("Adam"),
	_fGeneratorLearningRate(0.005f),
	_fDiscriminatorLearningRate(0.01f),
	_loss(create_loss(_sLoss))
{
	if (!_loss)
		throw invalid_argument("Unknown GAN loss: " + _sLoss);
}

GANTrain::~GANTrain() = default;

void GANTrain::set_iterations(int iIterations)
{
	_iIterations = iIterations;
}

void GANTrain::set_batchsize(Index iBatchSize)
{
	_iBatchSize = iBatchSize;
}

void GANTrain::set_latent_size(Index iLatentSize)
{
	_iLatentSize = iLatentSize;
}

void GANTrain::set_loss(const string& sLoss)
{
	unique_ptr<Loss> loss(create_loss(sLoss));
	if (!loss)
		throw invalid_argument("Unknown GAN loss: " + sLoss);
	_sLoss = sLoss;
	_loss.swap(loss);
}

void GANTrain::set_optimizer(const string& sOptimizer)
{
	_sOptimizer = sOptimizer;
}

void GANTrain::set_generator_learningrate(float fLearningRate)
{
	_fGeneratorLearningRate = fLearningRate;
}

void GANTrain::set_discriminator_learningrate(float fLearningRate)
{
	_fDiscriminatorLearningRate = fLearningRate;
}

void GANTrain::set_report_interval(int iReportInterval)
{
	if (iReportInterval < 0)
		throw invalid_argument("GAN report interval cannot be negative");
	_iReportInterval = iReportInterval;
}

void GANTrain::set_iteration_callback(IterationCallback callback)
{
	_iterationCallback = callback;
}

void GANTrain::fit(Net& generator, Net& discriminator,
	const RealSampleGenerator& generateRealSamples)
{
	if (_iIterations <= 0 || _iBatchSize <= 0 || _iLatentSize <= 0)
		throw invalid_argument("GAN iterations, batch size, and latent size must be positive");
	if (generator.size() == 0 || discriminator.size() == 0)
		throw invalid_argument("GAN generator and discriminator must contain layers");
	if (!generateRealSamples)
		throw invalid_argument("GAN real sample generator must be provided");

	vector<unique_ptr<Optimizer>> generatorOptimizers;
	initialize_optimizers(generator, generatorOptimizers, _fGeneratorLearningRate);
	vector<unique_ptr<Optimizer>> discriminatorOptimizers;
	initialize_optimizers(discriminator, discriminatorOptimizers, _fDiscriminatorLearningRate);

	MatrixFloat targetReal(_iBatchSize, 1);
	targetReal.setOnes();
	MatrixFloat targetFake(_iBatchSize, 1);
	targetFake.setZero();

	TrainModeReset resetTrainMode = { generator, discriminator };
	generator.set_train_mode(true);
	discriminator.set_train_mode(true);

	for (int iteration = 0; iteration < _iIterations; iteration++)
	{
		MatrixFloat real;
		generateRealSamples(_iBatchSize, real);
		if (real.rows() != _iBatchSize || real.cols() == 0)
			throw invalid_argument("GAN real sample generator returned an invalid batch shape");

		MatrixFloat latent(_iBatchSize, _iLatentSize);
		setRandomUniform(latent, -1.f, 1.f);

		vector<MatrixFloat> generatorOutputs;
		forward(generator, latent, generatorOutputs);
		const MatrixFloat& fake = generatorOutputs.back();

		vector<MatrixFloat> discriminatorInputsReal;
		vector<MatrixFloat> discriminatorInputsFake;
		forward(discriminator, real, discriminatorInputsReal);
		forward(discriminator, fake, discriminatorInputsFake);

		MatrixFloat gradientReal;
		_loss->compute_gradient(discriminatorInputsReal.back(), targetReal, gradientReal);
		MatrixFloat gradientFake;
		_loss->compute_gradient(discriminatorInputsFake.back(), targetFake, gradientFake);
		vector<MatrixFloat> unused;
		backward(discriminator, discriminatorInputsReal, gradientReal, unused);
		optimize(discriminator, discriminatorOptimizers);
		backward(discriminator, discriminatorInputsFake, gradientFake, unused);
		optimize(discriminator, discriminatorOptimizers);

		forward(discriminator, fake, discriminatorInputsFake);
		MatrixFloat generatorLossGradient;
		_loss->compute_gradient(discriminatorInputsFake.back(), targetReal, generatorLossGradient);
		vector<MatrixFloat> discriminatorGradients;
		backward(discriminator, discriminatorInputsFake, generatorLossGradient, discriminatorGradients);

		vector<MatrixFloat> generatorGradients;
		backward(generator, generatorOutputs, discriminatorGradients[0], generatorGradients);
		optimize(generator, generatorOptimizers);

		const bool reportIteration = _iterationCallback &&
			_iReportInterval > 0 &&
			(iteration % _iReportInterval == 0 || iteration == _iIterations - 1);
		if (reportIteration)
		{
			MatrixFloat reportLatent(_iBatchSize, _iLatentSize);
			setRandomUniform(reportLatent, -1.f, 1.f);
			MatrixFloat generated;
			generator.predict(reportLatent, generated);
			MatrixFloat realScores, generatedScores;
			discriminator.predict(real, realScores);
			discriminator.predict(generated, generatedScores);
			_iterationCallback(iteration, generated, realScores, generatedScores);
		}
	}
}

}
