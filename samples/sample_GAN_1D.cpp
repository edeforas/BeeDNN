#include <algorithm>
#include <iostream>

#include "GANTrain.h"
#include "Net.h"
#include "Matrix.h"
#include "LayerDense.h"
#include "LayerActivation.h"

using namespace std;
using namespace beednn;

static void make_real_samples(Index count, MatrixFloat& real)
{
	real.resize(count, 1);
	setRandomNormal(real, 0.f, 0.18f);
	for (Index i = 0; i < count; i++)
	{
		const float mean = (i % 2 == 0) ? -1.f : 1.f;
		real(i, 0) += mean;
	}
}

int main()
{
	cout << "Small 1D GAN: learn a two-mode real distribution" << endl;

	Net generator;
	generator.set_classification_mode(false);
	generator.add(new LayerDense(1, 16));
	generator.add(new LayerActivation("Tanh"));
	generator.add(new LayerDense(16, 1));
	generator.add(new LayerActivation("Tanh"));
	generator.init();
	generator.layer(0).set_first_layer(true);

	Net discriminator;
	discriminator.set_classification_mode(false);
	discriminator.add(new LayerDense(1, 24));
	discriminator.add(new LayerActivation("Tanh"));
	discriminator.add(new LayerDense(24, 1));
	discriminator.add(new LayerActivation("Sigmoid"));
	discriminator.init();

	GANTrain trainer;
	trainer.set_iterations(3000);
	trainer.set_batchsize(128);
	trainer.set_latent_size(1);
	trainer.set_loss("NonSaturatingBCE");
	trainer.set_optimizer("Adam");
	trainer.set_generator_learningrate(0.005f);
	trainer.set_discriminator_learningrate(0.01f);
	trainer.set_report_interval(500);
	trainer.set_iteration_callback(
		[](int iteration, const MatrixFloat& generated,
			const MatrixFloat& realScores, const MatrixFloat& fakeScores)
		{
			float generatedMin = generated(0, 0);
			float generatedMax = generated(0, 0);
			for (Index i = 1; i < generated.size(); i++)
			{
				generatedMin = min(generatedMin, generated(i, 0));
				generatedMax = max(generatedMax, generated(i, 0));
			}
			cout << "Iteration " << iteration
				<< "  discriminator(real)=" << realScores.mean()
				<< "  discriminator(fake)=" << fakeScores.mean()
				<< "  generated min/max=" << generatedMin << "/" << generatedMax
				<< endl;
		});

	trainer.fit(generator, discriminator, make_real_samples);
	return 0;
}
