#include <array>
#include <iostream>
#include <string>
#include <vector>

#include "Net.h"
#include "NetTrain.h"
#include "LayerDense.h"
#include "LayerEmbedding.h"
#include "LayerSoftmax.h"
#include "LayerTransformerEncoder.h"
#include "TextGeneration.h"

using namespace std;
using namespace beednn;

int main()
{
	const Index sequenceLength = 8;
	const Index modelSize = 8;
	const string paragraph = "bee learns from small examples. tiny models learn one character at a time. ";
	string trainingText;
	for (int repeat = 0; repeat < 8; repeat++)
		trainingText += paragraph;

	array<Index, 256> tokenForCharacter;
	tokenForCharacter.fill(-1);
	vector<char> vocabulary;
	for (unsigned char character : trainingText)
	{
		if (tokenForCharacter[character] == -1)
		{
			tokenForCharacter[character] = (Index)vocabulary.size();
			vocabulary.push_back((char)character);
		}
	}

	const Index sampleCount = (Index)trainingText.size() - sequenceLength;
	MatrixFloat samples(sampleCount, sequenceLength);
	MatrixFloat targets(sampleCount, 1);
	for (Index sample = 0; sample < sampleCount; sample++)
	{
		for (Index position = 0; position < sequenceLength; position++)
		{
			const unsigned char character = (unsigned char)trainingText[(size_t)(sample + position)];
			samples(sample, position) = (float)tokenForCharacter[character];
		}
		const unsigned char nextCharacter = (unsigned char)trainingText[(size_t)(sample + sequenceLength)];
		targets(sample, 0) = (float)tokenForCharacter[nextCharacter];
	}

	Net model;
	model.add(new LayerEmbedding((Index)vocabulary.size(), modelSize));
	LayerTransformerEncoder* transformer =
		new LayerTransformerEncoder(sequenceLength, modelSize, 16, 2);
	transformer->set_causal_mask(true);
	model.add(transformer);
	model.add(new LayerDense(sequenceLength * modelSize, (Index)vocabulary.size()));
	model.add(new LayerSoftmax());

	NetTrain trainer;
	trainer.set_epochs(100);
	trainer.set_batchsize(32);
	trainer.set_learningrate(0.003f);
	trainer.set_loss("SparseCategoricalCrossEntropy");
	trainer.set_train_data(samples, targets);
	trainer.set_epoch_callback([&trainer]()
	{
		if (trainer.get_train_loss().size() % 10 == 0)
			cout << "Epoch " << trainer.get_train_loss().size()
				<< " loss=" << trainer.get_current_train_loss()
				<< " accuracy=" << trainer.get_current_train_accuracy() << "%" << endl;
	});

	cout << "Training a tiny character-level causal language model (" << vocabulary.size()
		<< " characters, context " << sequenceLength << ")..." << endl;
	trainer.fit(model);

	const string prompt = "bee learns";
	vector<Index> seedTokens;
	for (char character : prompt)
	{
		const Index token = tokenForCharacter[(unsigned char)character];
		if (token >= 0)
			seedTokens.push_back(token);
	}

	const vector<Index> generatedTokens =
		generate_greedy(model, seedTokens, sequenceLength, 80);
	string generated;
	for (Index token : generatedTokens)
		generated.push_back(vocabulary[(size_t)token]);

	cout << endl << "Prompt and continuation:" << endl << generated << endl;
	return 0;
}
