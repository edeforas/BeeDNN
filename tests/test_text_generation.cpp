#include <cstdlib>
#include <iostream>
#include <vector>

#include "LayerDense.h"
#include "Net.h"
#include "TextGeneration.h"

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

int main()
{
	Net model;
	LayerDense* outputLayer = new LayerDense(2, 3);
	outputLayer->weights()[0]->setZero();
	outputLayer->biases()[0]->setZero();
	(*outputLayer->biases()[0])(0, 2) = 1.f;
	model.add(outputLayer);

	const vector<Index> seedTokens = { 1 };
	const vector<Index> generated = generate_greedy(model, seedTokens, 2, 2);
	test(generated.size() == 3, "generated token count includes seed tokens");
	test(generated[0] == 1 && generated[1] == 2 && generated[2] == 2,
		"greedy decoding selects the highest-scoring token");

	return 0;
}
