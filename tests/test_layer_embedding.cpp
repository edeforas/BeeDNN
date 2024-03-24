#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "LayerEmbedding.h"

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
	LayerEmbedding embedding(4, 2);
	MatrixFloat* weights = embedding.weights()[0];
	(*weights)(0, 0) = 0.1f;
	(*weights)(0, 1) = 0.2f;
	(*weights)(1, 0) = 1.1f;
	(*weights)(1, 1) = 1.2f;
	(*weights)(2, 0) = 2.1f;
	(*weights)(2, 1) = 2.2f;
	(*weights)(3, 0) = 3.1f;
	(*weights)(3, 1) = 3.2f;

	MatrixFloat tokens(2, 3);
	tokens(0, 0) = 1.f;
	tokens(0, 1) = 2.f;
	tokens(0, 2) = 1.f;
	tokens(1, 0) = 0.f;
	tokens(1, 1) = 2.f;
	tokens(1, 2) = 3.f;

	MatrixFloat output;
	embedding.forward(tokens, output);
	test(output.rows() == 2 && output.cols() == 6, "embedding output shape");
	test(fabsf(output(0, 0) - 1.1f) < 1.e-6f
		&& fabsf(output(0, 5) - 1.2f) < 1.e-6f, "embedding token lookup");

	MatrixFloat outputGradient(2, 6);
	for (Index i = 0; i < outputGradient.size(); i++)
		outputGradient(i) = (float)(i + 1);
	MatrixFloat inputGradient;
	embedding.backpropagation(tokens, outputGradient, inputGradient);

	MatrixFloat* weightGradient = embedding.gradient_weights()[0];
	test(fabsf((*weightGradient)(0, 0) - 3.5f) < 1.e-6f, "gradient for first token");
	test(fabsf((*weightGradient)(1, 0) - 3.f) < 1.e-6f, "accumulated gradient for repeated token");
	test(fabsf((*weightGradient)(2, 1) - 7.f) < 1.e-6f, "gradient for shared token across samples");
	test(inputGradient.size() == tokens.size() && inputGradient.squaredNorm() == 0.f,
		"token IDs do not receive gradients");

	MatrixFloat invalidToken(1, 1);
	invalidToken(0, 0) = 4.f;
	bool rejectedInvalidToken = false;
	try
	{
		embedding.forward(invalidToken, output);
	}
	catch (const out_of_range&)
	{
		rejectedInvalidToken = true;
	}
	test(rejectedInvalidToken, "reject token IDs outside the vocabulary");

	return 0;
}
