/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include "NetUtil.h"
#include "Net.h"
#include "NetTrain.h"
#include "Layer.h"
#include "Matrix.h"

#include "LayerActivation.h"
#include "LayerChannelBias.h"
#include "LayerConvolution2D.h"
#include "LayerDense.h"
#include "LayerEmbedding.h"
#include "LayerDot.h"
#include "LayerDropout.h"
#include "LayerGain.h"
#include "LayerBias.h"
#include "LayerAffine.h"
#include "LayerGaussianNoise.h"
#include "LayerGlobalBias.h"
#include "LayerGlobalGain.h"
#include "LayerGlobalAffine.h"
#include "LayerMaxPool2D.h"
#include "LayerGlobalMaxPool2D.h"
#include "LayerCRelu.h"
#include "LayerPRelu.h"
#include "LayerRRelu.h"
#include "LayerSoftmax.h"
#include "LayerSoftmin.h"
#include "LayerUniformNoise.h"
#include "LayerTimeDistributedBias.h"
#include "LayerTimeDistributedDot.h"
#include "LayerTimeDistributedDense.h"
#include "LayerSimplestRNN.h"
#include "LayerBatchNormalization.h"
#include "LayerFactory.h"
#include "NetTrain.h"

#include "JsonFile.h"

#include <string>
#include <sstream>
#include <cstring>

using namespace std;
namespace beednn {

namespace NetUtil {
	/////////////////////////////////////////////////////////////////////////////////////////////////
	void save(const string& sFile,const Net& model, const NetTrain& trainParams)
	{
		// save trained model and train parameters
		JsonFileWriter jf;

		jf.add("Engine", string("BeeDNN"));
		jf.add("Problem", string(model.is_classification_mode() ? "Classification" : "Regression"));

		// write optimizer settings
		jf.enter_section("Optimizer");
		jf.add("Optimizer", trainParams.get_optimizer());
		jf.add("LearningRate", trainParams.get_learningrate());
		jf.add("Epochs", trainParams.get_epochs());
		jf.add("Decay", trainParams.get_decay());
		jf.add("Momentum", trainParams.get_momentum());
		jf.add("Patience", trainParams.get_patience());
		jf.add("BatchSize", (int)trainParams.get_batchsize());
		jf.add("Loss", trainParams.get_loss());
		jf.add("KeepBest", trainParams.get_keepbest());
		jf.add("ReboostEveryEpochs", trainParams.get_reboost_every_epochs());
		jf.add("ClassBalancingWeightLoss", trainParams.get_classbalancing());
		if (!trainParams.get_regularizer().empty())
		{
			jf.add("Regularizer", trainParams.get_regularizer());
			jf.add("RegularizerParameter", trainParams.get_regularizer_parameter());
		}
		jf.leave_section();

		// write layers
		auto layers = model.layers();

		jf.add("NbLayers", (int)layers.size());

		for (size_t i = 0; i < layers.size(); i++)
		{
			Layer* layer = layers[i];

			stringstream ssi; ssi << "Layer_" << i;
			string sLayer = ssi.str();

			jf.enter_section(sLayer);
			jf.add("Type", layer->type());

			if (layer->has_weights())
			{
				jf.add("WeightInitializer", layer->weight_initializer());
				vector<MatrixFloat*> pW = layer->weights();
				for (size_t j = 0; j < pW.size(); j++)
					jf.add_array("Weight_" + to_string(j), (int)pW[j]->size(), pW[j]->data());
			}

			if (layer->has_biases())
			{
				jf.add("BiasInitializer", layer->bias_initializer());
				vector<MatrixFloat*> pB = layer->biases();
				for (size_t j = 0; j < pB.size(); j++)
					jf.add_array("Bias_" + to_string(j), (int)pB[j]->size(), pB[j]->data());
			}

			if (layer->type() == "Dense")
			{
				auto l = static_cast<const LayerDense*>(layer);
				jf.add("InputSize", (int)l->input_size());
				jf.add("OutputSize", (int)l->output_size());
			}

			else if (layer->type() == "Embedding")
			{
				auto l = static_cast<const LayerEmbedding*>(layer);
				jf.add("VocabularySize", (int)l->vocabulary_size());
				jf.add("EmbeddingSize", (int)l->embedding_size());
			}

			else if (layer->type() == "Dot")
			{
				auto l = static_cast<const LayerDense*>(layer);
				jf.add("InputSize", (int)l->input_size());
				jf.add("OutputSize", (int)l->output_size());
			}

			else if (layer->type() == "ChannelBias")
			{
				auto l = static_cast<const LayerChannelBias*>(layer);

				Index iRows, iCols, iChannels;
				l->get_params(iRows, iCols, iChannels);

				jf.add("Rows", (int)iRows);
				jf.add("Cols", (int)iCols);
				jf.add("Channels", (int)iChannels);
			}

			else if (layer->type() == "Dropout")
			{
				auto l = static_cast<const LayerDropout*>(layer);
				jf.add("Rate", l->get_rate());
			}

			else if (layer->type() == "RRelu")
			{
				auto l = static_cast<const LayerRRelu*>(layer);
				float alpha1, alpha2;
				l->get_params(alpha1, alpha2);
				jf.add("Alpha1", alpha1);
				jf.add("Alpha2", alpha2);
			}

			else if (layer->type() == "GaussianNoise")
			{
				auto l = static_cast<const LayerGaussianNoise*>(layer);
				jf.add("Noise", l->get_noise());
			}
			else if (layer->type() == "UniformNoise")
			{
				auto l = static_cast<const LayerUniformNoise*>(layer);
				jf.add("Noise", l->get_noise());
			}
			else if (layer->type() == "MaxPool2D")
			{
				auto l = static_cast<const LayerMaxPool2D*>(layer);

				Index inRows, inCols, iChannels, rowFactor, colFactor;
				l->get_params(inRows, inCols, iChannels, rowFactor, colFactor);

				jf.add("InRows", (int)inRows);
				jf.add("InCols", (int)inCols);
				jf.add("Channels", (int)iChannels);
				jf.add("RowFactor", (int)rowFactor);
				jf.add("ColFactor", (int)colFactor);
			}

			else if (layer->type() == "GlobalMaxPool2D")
			{
				auto l = static_cast<const LayerGlobalMaxPool2D*>(layer);

				Index inRows, inCols, iChannels;
				l->get_params(inRows, inCols, iChannels);

				jf.add("InRows", (int)inRows);
				jf.add("InCols", (int)inCols);
				jf.add("Channels", (int)iChannels);
			}

			else if (layer->type() == "Convolution2D")
			{
				auto l = static_cast<const LayerConvolution2D*>(layer);

				Index inRows, inCols, inChannels, kernelRows, kernelCols, outChannels, rowStride, colStride;
				l->get_params(inRows, inCols, inChannels, kernelRows, kernelCols, outChannels, rowStride, colStride);

				jf.add("InRows", (int)inRows);
				jf.add("InCols", (int)inCols);
				jf.add("InChannels", (int)inChannels);
				jf.add("KernelRows", (int)kernelRows);
				jf.add("KernelCols", (int)kernelCols);
				jf.add("RowStride", (int)rowStride);
				jf.add("ColStride", (int)colStride);
				jf.add("OutChannels", (int)outChannels);
			}

			else if (layer->type() == "TimeDistributedBias")
			{
				auto l = static_cast<const LayerTimeDistributedBias*>(layer);
				jf.add("FrameSize", l->frame_size());
			}

			else if (layer->type() == "TimeDistributedDot")
			{
				auto l = static_cast<const LayerTimeDistributedDot*>(layer);
				jf.add("InFrameSize", l->in_frame_size());
				jf.add("OutFrameSize", l->out_frame_size());
			}

			else if (layer->type() == "TimeDistributedDense")
			{
				auto l = static_cast<const LayerTimeDistributedDense*>(layer);
				jf.add("InFrameSize", l->in_frame_size());
				jf.add("OutFrameSize", l->out_frame_size());
			}

			else if (layer->type() == "BatchNormalization")
			{
				auto l = static_cast<const LayerBatchNormalization*>(layer);
				jf.add("Size", (int)l->get_size());
				jf.add("Momentum", l->get_momentum());
				jf.add("Epsilon", l->get_epsilon());
			}

			else if (layer->type() == "SimplestRNN")
			{
				//LayerSimplestRNN* l = static_cast<LayerSimplestRNN*>(layer);
				//TODO
			}

			jf.leave_section();
		}

		jf.save(sFile);
	}

	bool load(const string& sFile, Net& model, NetTrain& trainParams)
	{
		JsonFileReader jf;
		if (!jf.load(sFile))
			return false;

		const JsonValue& root = jf.root();
		model.clear();
		model.set_classification_mode(!root.has("Problem") ||
			root.get("Problem").string_value() != "Regression");

		if (root.has("Optimizer"))
		{
			const JsonValue& optimizer = root.get("Optimizer");
			if (optimizer.has("Optimizer"))
				trainParams.set_optimizer(optimizer.get("Optimizer").string_value());
			if (optimizer.has("LearningRate"))
				trainParams.set_learningrate(optimizer.get("LearningRate").float_value());
			if (optimizer.has("Epochs"))
				trainParams.set_epochs(optimizer.get("Epochs").int_value());
			if (optimizer.has("Decay"))
				trainParams.set_decay(optimizer.get("Decay").float_value());
			if (optimizer.has("Momentum"))
				trainParams.set_momentum(optimizer.get("Momentum").float_value());
			if (optimizer.has("Patience"))
				trainParams.set_patience(optimizer.get("Patience").int_value());
			if (optimizer.has("BatchSize"))
				trainParams.set_batchsize(optimizer.get("BatchSize").int_value());
			if (optimizer.has("Loss"))
				trainParams.set_loss(optimizer.get("Loss").string_value());
			if (optimizer.has("KeepBest"))
				trainParams.set_keepbest(optimizer.get("KeepBest").bool_value());
			if (optimizer.has("ReboostEveryEpochs"))
				trainParams.set_reboost_every_epochs(optimizer.get("ReboostEveryEpochs").int_value());
			if (optimizer.has("ClassBalancingWeightLoss"))
				trainParams.set_classbalancing(optimizer.get("ClassBalancingWeightLoss").bool_value());
			if (optimizer.has("Regularizer"))
				trainParams.set_regularizer(
					optimizer.get("Regularizer").string_value(),
					optimizer.has("RegularizerParameter") ?
						optimizer.get("RegularizerParameter").float_value() : -1.f);
		}

		const int nbLayers = root.has("NbLayers") ? root.get("NbLayers").int_value() : 0;
		for (int i = 0; i < nbLayers; ++i)
		{
			const string sectionName = "Layer_" + to_string(i);
			if (!root.has(sectionName))
				continue;

			const JsonValue& layerJson = root.get(sectionName);
			if (!layerJson.has("Type"))
				continue;

			const string type = layerJson.get("Type").string_value();
			float arg1 = layerJson.has("InputSize") ? (float)layerJson.get("InputSize").int_value() :
				(layerJson.has("VocabularySize") ? (float)layerJson.get("VocabularySize").int_value() :
				(layerJson.has("SequenceLength") ? (float)layerJson.get("SequenceLength").int_value() :
				(layerJson.has("Size") ? (float)layerJson.get("Size").int_value() :
				(layerJson.has("InRows") ? (float)layerJson.get("InRows").int_value() : 0.f))));
			float arg2 = layerJson.has("OutputSize") ? (float)layerJson.get("OutputSize").int_value() :
				(layerJson.has("EmbeddingSize") ? (float)layerJson.get("EmbeddingSize").int_value() :
				(layerJson.has("ModelSize") ? (float)layerJson.get("ModelSize").int_value() :
				(layerJson.has("InCols") ? (float)layerJson.get("InCols").int_value() : 0.f)));
			float arg3 = layerJson.has("InChannels") ? (float)layerJson.get("InChannels").int_value() :
				(layerJson.has("FeedForwardSize") ? (float)layerJson.get("FeedForwardSize").int_value() :
				(layerJson.has("Channels") ? (float)layerJson.get("Channels").int_value() : 0.f));
			float arg4 = layerJson.has("KernelRows") ? (float)layerJson.get("KernelRows").int_value() :
				(layerJson.has("Heads") ? (float)layerJson.get("Heads").int_value() :
				(layerJson.has("RowFactor") ? (float)layerJson.get("RowFactor").int_value() : 0.f));
			float arg5 = layerJson.has("KernelCols") ? (float)layerJson.get("KernelCols").int_value() :
				(layerJson.has("AttentionDropoutRate") ? (float)layerJson.get("AttentionDropoutRate").float_value() :
				(layerJson.has("ColFactor") ? (float)layerJson.get("ColFactor").int_value() : 0.f));
			float arg6 = layerJson.has("OutChannels") ? (float)layerJson.get("OutChannels").int_value() :
				(layerJson.has("RowStride") ? (float)layerJson.get("RowStride").int_value() : 0.f);
			float arg7 = layerJson.has("ColStride") ? (float)layerJson.get("ColStride").int_value() : 0.f;
			float arg8 = layerJson.has("Heads") ? (float)layerJson.get("Heads").int_value() : 0.f;

			Layer* layer = nullptr;
			try
			{
				layer = LayerFactory::create(type, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8);
			}
			catch (...)
			{
				return false;
			}
			if (!layer)
				continue;

			if (type == "BatchNormalization")
			{
				LayerBatchNormalization* batchNorm =
					static_cast<LayerBatchNormalization*>(layer);
				if (layerJson.has("Momentum"))
					batchNorm->set_momentum(layerJson.get("Momentum").float_value());
				if (layerJson.has("Epsilon"))
					batchNorm->set_epsilon(layerJson.get("Epsilon").float_value());
			}

			if (layerJson.has("WeightInitializer"))
				layer->set_weight_initializer(layerJson.get("WeightInitializer").string_value());
			if (layerJson.has("BiasInitializer"))
				layer->set_bias_initializer(layerJson.get("BiasInitializer").string_value());
			layer->init();

			for (size_t j = 0; j < 16; ++j)
			{
				const string key = "Weight_" + to_string(j);
				if (!layerJson.has(key))
					break;
				vector<MatrixFloat*> weights = layer->weights();
				if (j >= weights.size())
					break;
				const vector<float> values = layerJson.get(key).float_array();
				MatrixFloat* weight = weights[j];
				if ((Index)values.size() == weight->size())
					memcpy(weight->data(), values.data(), values.size() * sizeof(float));
			}

			for (size_t j = 0; j < 16; ++j)
			{
				const string key = "Bias_" + to_string(j);
				if (!layerJson.has(key))
					break;
				vector<MatrixFloat*> biases = layer->biases();
				if (j >= biases.size())
					break;
				const vector<float> values = layerJson.get(key).float_array();
				MatrixFloat* bias = biases[j];
				if ((Index)values.size() == bias->size())
					memcpy(bias->data(), values.data(), values.size() * sizeof(float));
			}

			model.add(layer);
		}

		model.set_train_mode(false);
		return true;
	}

	bool read(const string& sFile, Net& model, NetTrain& trainParams)
	{
		return load(sFile, model, trainParams);
	}
	/////////////////////////////////////////////////////////////////////////////////////////////////
}
}
