#include <cmath>
#include <cstdlib>
#include <iostream>

#include "LayerActivation.h"
#include "Net.h"
#include "NetTrain.h"
#include "Loss.h"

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
	model.set_classification_mode(false);
	model.add(new LayerActivation("Identity"));

	MatrixFloat samples, truth;
	samples.setZero(3, 2);
	truth.resize(3, 2);
	truth(0, 0) = 1.f;
	truth(0, 1) = 0.f;
	truth(1, 0) = 0.f;
	truth(1, 1) = 2.f;
	truth(2, 0) = 1.f;
	truth(2, 1) = 1.f;

	NetTrain trainer;
	trainer.set_epochs(1);
	trainer.set_batchsize(2);
	trainer.set_validation_batchsize(2);
	trainer.set_loss("MeanSquaredError");
	trainer.set_train_data(samples, truth);
	trainer.set_validation_data(samples, truth);
	trainer.fit(model);

	const float expectedLoss = (0.5f + 2.f + 1.f) / 3.f;
	test(fabsf(trainer.get_current_train_loss() - expectedLoss) < 1.e-6f,
		"training loss averages samples across a partial batch");
	test(fabsf(trainer.get_current_validation_loss() - expectedLoss) < 1.e-6f,
		"validation loss averages samples across a partial batch");
	trainer.set_validation_batchsize(1);
	test(fabsf(trainer.compute_loss_accuracy(samples, truth) - expectedLoss) < 1.e-6f,
		"reported loss is independent of validation batch size");

	MatrixFloat predicted, targets, loss, gradient;
	predicted.resize(2, 1);
	targets.resize(2, 1);
	predicted(0) = 0.8f;
	predicted(1) = -0.2f;
	targets(0) = 1.f;
	targets(1) = 0.f;

	Loss* leastSquares = create_loss("LeastSquaresGAN");
	leastSquares->compute(predicted, targets, loss);
	leastSquares->compute_gradient(predicted, targets, gradient);
	test(fabsf(loss(0) - 0.04f) < 1.e-6f, "LeastSquaresGAN real loss");
	test(fabsf(gradient(1) - (-0.4f)) < 1.e-6f, "LeastSquaresGAN fake gradient");
	delete leastSquares;

	Loss* wasserstein = create_loss("WassersteinGAN");
	wasserstein->compute(predicted, targets, loss);
	wasserstein->compute_gradient(predicted, targets, gradient);
	test(fabsf(loss(0) - (-0.8f)) < 1.e-6f, "WassersteinGAN real loss");
	test(fabsf(gradient(1) - 1.f) < 1.e-6f, "WassersteinGAN fake gradient");
	delete wasserstein;

	Loss* hinge = create_loss("HingeGAN");
	hinge->compute(predicted, targets, loss);
	hinge->compute_gradient(predicted, targets, gradient);
	test(fabsf(loss(0) - 0.2f) < 1.e-6f, "HingeGAN real loss");
	test(fabsf(gradient(1) - 1.f) < 1.e-6f, "HingeGAN fake gradient");
	delete hinge;

	Loss* nonSaturating = create_loss("NonSaturatingBCE");
	predicted(0) = 0.8f;
	predicted(1) = 0.2f;
	targets(0) = 1.f;
	targets(1) = 1.f;
	nonSaturating->compute_gradient(predicted, targets, gradient);
	test(fabsf(gradient(0) + 1.25f) < 1.e-6f, "NonSaturatingBCE generator gradient");
	delete nonSaturating;

	MatrixFloat gradientInput(2, 2);
	gradientInput(0, 0) = 1.f;
	gradientInput(0, 1) = 0.f;
	gradientInput(1, 0) = 0.f;
	gradientInput(1, 1) = 1.f;
	MatrixFloat penalty;

	Loss* wganGp = create_loss("WGANGP");
	wganGp->compute_gradient_penalty(gradientInput, 10.f, penalty);
	test(fabsf(penalty(0)) < 1.e-6f, "WGANGP unit-gradient penalty");
	delete wganGp;

	Loss* r1 = create_loss("R1Regularization");
	r1->compute_gradient_penalty(gradientInput, 5.f, penalty);
	test(fabsf(penalty(0) - 5.f) < 1.e-6f, "R1 regularization penalty");
	delete r1;

	cout << "NetTrain loss aggregation test passed." << endl;
	return 0;
}
