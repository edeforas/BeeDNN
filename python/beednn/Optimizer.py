"""
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT license that can be found
    in the LICENSE.txt file.
"""

import numpy as np

#######################################################################################
class Optimizer:
  def optimize(self,w,dw):
    pass
#######################################################################################
#gradient descent algorithm using only gradient sign
class OptimizerStep(Optimizer):
  lr = 0.01
  def optimize(self,w,dw):
    return w - np.sign(dw) * self.lr
#######################################################################################
#classical gradient descent algorithm
class OptimizerSGD(Optimizer):
  lr = 0.01
  def optimize(self,w,dw):
    return w - dw * self.lr
#######################################################################################
# Momentum from https://cs231n.github.io/neural-networks-3/#sgd
# simplification of below Ng momentum, (avoid one mult)
class OptimizerMomentum(Optimizer):
  lr = 0.01 # is 0.1*(1-momentum)
  momentum = 0.9
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.v = dw
      self.init = True

    self.v = self.v * self.momentum + dw * self.lr
    return w - self.v
#######################################################################################
# Andrew Ng definition of momentum
class OptimizerMomentumNg(Optimizer):
  lr = 0.1 # can be high since gradient is smoothed
  momentum = 0.9
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.v = dw
      self.init = True

    self.v = self.v * self.momentum + dw * (1.-self.momentum) #recursive averaging
    return w - self.v*self.lr # sgd update step with smoothed gradient
#######################################################################################
# Nesterov from https://cs231n.github.io/neural-networks-3/#sgd
class OptimizerNesterov(Optimizer):
  lr = 0.01
  momentum = 0.9
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.v = 0. * w
      self.init = True

    v_prev = self.v # back this up
    self.v = self.momentum * self.v - self.lr * dw # velocity update stays the same
    w += -self.momentum * v_prev + (1. + self.momentum) * self.v # position update changes form
    return w
#######################################################################################
# RPROP-  as in : https://pdfs.semanticscholar.org/df9c/6a3843d54a28138a596acc85a96367a064c2.pdf
# or in paper : Improving the Rprop Learning Algorithm (Christian Igel and Michael Husken)
class OptimizerRPROPm(Optimizer):
  init = False
  
  def optimize(self,w,dw):
    if not self.init:
      self.mu = 0.0125 * np.ones(w.shape)
      self.olddw = dw
      self.init = True
      
    sg = np.sign(dw * self.olddw)
    self.mu[sg < 0.] *= 0.5
    self.mu[sg > 0.] *= 1.2
    np.maximum(self.mu,1.e-6,self.mu)
    np.minimum(self.mu,50.,self.mu)

    w = w - self.mu * np.sign(dw)
    self.olddw = dw
    return w
#######################################################################################
#from https://towardsdatascience.com/adam-latest-trends-in-deep-learning-optimization-6be9a291375c
class OptimizerAdam(Optimizer): #Adam, with first step bias correction
  beta1=0.9
  beta2=0.999
  lr = 0.001
  epsilon=1.e-8
  init = False

  def optimize(self,w,dw):
    if not self.init:
      self.v = 0. * dw
      self.m=self.v
      self.beta1_prod=self.beta1
      self.beta2_prod=self.beta2
      self.init = True

    self.m = self.m*self.beta1+(1.-self.beta1)*dw
    self.v = self.v*self.beta2+(1.-self.beta2)*(dw**2)
    w -= self.lr/(1.-self.beta1_prod) * self.m / (np.sqrt(self.v/(1.-self.beta2_prod)) + self.epsilon)
    self.beta1_prod=self.beta1_prod*self.beta1
    self.beta2_prod=self.beta2_prod*self.beta2
    return w
#######################################################################################
class OptimizerAdamW(Optimizer):
  beta1=0.9
  beta2=0.999
  lr = 0.01
  epsilon=1.e-8
  init = False
  lambda_regul=0.000001

  def optimize(self,w,dw):
    if not self.init:
      self.v = 0. * dw
      self.m=self.v
      self.beta1_prod=self.beta1
      self.beta2_prod=self.beta2
      self.init = True

    self.m = self.m*self.beta1+(1.-self.beta1)*dw
    self.v = self.v*self.beta2+(1.-self.beta2)*(dw**2)
    w -= self.lr/(1.-self.beta1_prod) * self.m / (np.sqrt(self.v/(1.-self.beta2_prod)) + self.epsilon)
    w -= self.lr*self.lambda_regul*w
    self.beta1_prod=self.beta1_prod*self.beta1
    self.beta2_prod=self.beta2_prod*self.beta2
    return w
#######################################################################################
class OptimizerAdamax(Optimizer):
  beta1=0.9
  beta2=0.999
  lr = 0.01
  epsilon=1.e-8
  init = False

  def optimize(self,w,dw):
    if not self.init:
      self.v = 0. * dw
      self.m=self.v
      self.beta1_prod=self.beta1
      self.init = True

    self.m = self.m*self.beta1+(1.-self.beta1)*dw
    self.v = np.maximum(self.beta2 * self.v, np.abs(dw))+self.epsilon
    w -= self.lr/(1.-self.beta1_prod) * self.m / self.v
    self.beta1_prod=self.beta1_prod*self.beta1
    return w
#######################################################################################
class OptimizerNadam(Optimizer):
  beta1=0.9
  beta2=0.999
  lr = 0.01
  epsilon=1.e-8
  init = False

  def optimize(self,w,dw):
    if not self.init:
      self.v = 0. * dw
      self.m=self.v
      self.beta1_prod=self.beta1
      self.beta2_prod=self.beta2
      self.init = True

    self.m = self.m*self.beta1+(1.-self.beta1)*dw
    self.v = self.v*self.beta2+(1.-self.beta2)*(dw**2)

    m_hat = self.m / (1 - self.beta1_prod) + (1 - self.beta1) * dw / (1 - self.beta1_prod)
    w -=  self.lr * m_hat / (np.sqrt(self.v / (1 - self.beta2_prod)) + self.epsilon)

    self.beta1_prod=self.beta1_prod*self.beta1
    self.beta2_prod=self.beta2_prod*self.beta2
    return w
#######################################################################################
class OptimizerAmsgrad(Optimizer):
  beta1=0.9
  beta2=0.999
  lr = 0.01
  epsilon=1.e-8
  init = False

  def optimize(self,w,dw):
    if not self.init:
      self.v = 0. * dw
      self.v_hat=self.v
      self.m=self.v
      self.init = True

    self.m = self.m*self.beta1+(1.-self.beta1)*dw
    self.v = self.v*self.beta2+(1.-self.beta2)*(dw**2)
    self.v_hat = np.maximum(self.v, self.v_hat)
    w -= self.lr * self.m / (np.sqrt(self.v_hat) + self.epsilon)
    return w
#######################################################################################
class OptimizerAdadelta(Optimizer):
  lr = 1.0
  rho = 0.95
  epsilon = 1.e-6
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.eg = 0. * dw
      self.edelta = 0. * dw
      self.init = True
    self.eg = self.rho * self.eg + (1. - self.rho) * dw**2
    delta = np.sqrt(self.edelta + self.epsilon) / np.sqrt(self.eg + self.epsilon) * dw
    w -= self.lr * delta
    self.edelta = self.rho * self.edelta + (1. - self.rho) * delta**2
    return w
#######################################################################################
class OptimizerAdaBelief(Optimizer):
  beta1 = 0.9
  beta2 = 0.999
  lr = 0.001
  epsilon = 1.e-8
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.m = 0. * dw
      self.s = 0. * dw
      self.beta1_prod = self.beta1
      self.beta2_prod = self.beta2
      self.init = True
    self.m = self.beta1 * self.m + (1. - self.beta1) * dw
    residual = dw - self.m
    self.s = self.beta2 * self.s + (1. - self.beta2) * residual**2
    m_hat = self.m / (1. - self.beta1_prod)
    s_hat = self.s / (1. - self.beta2_prod)
    w -= self.lr * m_hat / (np.sqrt(s_hat) + self.epsilon)
    self.beta1_prod *= self.beta1
    self.beta2_prod *= self.beta2
    return w
#######################################################################################
class OptimizerAdaBound(Optimizer):
  beta1 = 0.9
  beta2 = 0.999
  lr = 0.001
  epsilon = 1.e-8
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.m = 0. * dw
      self.v = 0. * dw
      self.beta1_prod = self.beta1
      self.beta2_prod = self.beta2
      self.step = 0
      self.init = True
    self.step += 1
    self.m = self.beta1 * self.m + (1. - self.beta1) * dw
    self.v = self.beta2 * self.v + (1. - self.beta2) * dw**2
    m_hat = self.m / (1. - self.beta1_prod)
    v_hat = self.v / (1. - self.beta2_prod)
    step_size = self.lr / (np.sqrt(v_hat) + self.epsilon)
    final_lr = np.clip(step_size, 0.1, 1.0 / (1.0 + 0.001 * self.step))
    w -= final_lr * m_hat
    self.beta1_prod *= self.beta1
    self.beta2_prod *= self.beta2
    return w
#######################################################################################
class OptimizerRAdam(Optimizer):
  beta1 = 0.9
  beta2 = 0.999
  lr = 0.001
  epsilon = 1.e-8
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.m = 0. * dw
      self.v = 0. * dw
      self.beta1_prod = self.beta1
      self.beta2_prod = self.beta2
      self.step = 0
      self.init = True
    self.step += 1
    self.m = self.beta1 * self.m + (1. - self.beta1) * dw
    self.v = self.beta2 * self.v + (1. - self.beta2) * dw**2
    m_hat = self.m / (1. - self.beta1_prod)
    rho_inf = 2. / (1. - self.beta2) - 1.
    rho = rho_inf - 2. * self.step * self.beta2_prod / (1. - self.beta2_prod)
    if rho > 5:
      rect = np.sqrt((rho - 4.) * (rho - 2.) * rho_inf /
                     ((rho_inf - 4.) * (rho_inf - 2.) * rho))
      v_hat = self.v / (1. - self.beta2_prod)
      w -= self.lr * rect * m_hat / (np.sqrt(v_hat) + self.epsilon)
    else:
      w -= self.lr * m_hat
    self.beta1_prod *= self.beta1
    self.beta2_prod *= self.beta2
    return w
#######################################################################################
class OptimizerLAMB(Optimizer):
  beta1 = 0.9
  beta2 = 0.999
  lr = 0.001
  epsilon = 1.e-8
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.m = 0. * dw
      self.v = 0. * dw
      self.beta1_prod = self.beta1
      self.beta2_prod = self.beta2
      self.init = True
    self.m = self.beta1 * self.m + (1. - self.beta1) * dw
    self.v = self.beta2 * self.v + (1. - self.beta2) * dw**2
    m_hat = self.m / (1. - self.beta1_prod)
    v_hat = self.v / (1. - self.beta2_prod)
    update = m_hat / (np.sqrt(v_hat) + self.epsilon)
    ratio = np.linalg.norm(w) / max(np.linalg.norm(update), self.epsilon)
    w -= self.lr * ratio * update
    self.beta1_prod *= self.beta1
    self.beta2_prod *= self.beta2
    return w
#######################################################################################
class OptimizerLion(Optimizer):
  beta1 = 0.9
  beta2 = 0.99
  lr = 0.0001
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.m = 0. * dw
      self.init = True
    update = self.beta1 * self.m + (1. - self.beta1) * dw
    w -= self.lr * np.sign(update)
    self.m = self.beta2 * self.m + (1. - self.beta2) * dw
    return w
#######################################################################################
class OptimizerLookahead(Optimizer):
  lr = 0.001
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.m = 0. * dw
      self.v = 0. * dw
      self.slow = w.copy()
      self.step = 0
      self.beta1_prod = 0.9
      self.beta2_prod = 0.999
      self.init = True
    self.m = 0.9 * self.m + 0.1 * dw
    self.v = 0.999 * self.v + 0.001 * dw**2
    w -= self.lr * (self.m / (1. - self.beta1_prod)) / \
         (np.sqrt(self.v / (1. - self.beta2_prod)) + 1.e-8)
    self.beta1_prod *= 0.9
    self.beta2_prod *= 0.999
    self.step += 1
    if self.step % 5 == 0:
      self.slow += 0.5 * (w - self.slow)
      w = self.slow.copy()
    return w
#######################################################################################
class OptimizerSophia(Optimizer):
  lr = 0.001
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.m = 0. * dw
      self.h = 0. * dw
      self.init = True
    self.m = 0.9 * self.m + 0.1 * dw
    self.h = 0.99 * self.h + 0.01 * dw**2
    update = np.clip(self.m / np.maximum(self.h, 1.e-6), -0.1, 0.1)
    w -= self.lr * update
    return w
#######################################################################################
class OptimizerFTRL(Optimizer):
  lr = 0.1
  l1 = 0.01
  init = False
  def optimize(self,w,dw):
    if not self.init:
      self.z = 0. * dw
      self.n = 0. * dw
      self.init = True
    old_n = self.n.copy()
    self.n += dw**2
    sigma = (np.sqrt(self.n) - np.sqrt(old_n)) / self.lr
    self.z += dw - sigma * w
    active = np.abs(self.z) > self.l1
    w[:] = np.where(active,
                    -(self.z - np.sign(self.z) * self.l1) /
                    (self.n / self.lr + 1.), 0.)
    return w
#######################################################################################
def create(sOptimizer):
  if sOptimizer=="Step":
    return OptimizerStep()
  if sOptimizer=="SGD":
    return OptimizerSGD()
  if sOptimizer=="Momentum":
    return OptimizerMomentum()
  if sOptimizer=="MomentumNg":
    return OptimizerMomentumNg()
  if sOptimizer=="Nesterov":
    return OptimizerNesterov()
  if sOptimizer=="RPROPm":
    return OptimizerRPROPm()
  if sOptimizer=="Adam":
    return OptimizerAdam()
  if sOptimizer=="AdamW":
    return OptimizerAdamW()
  if sOptimizer=="Adamax":
    return OptimizerAdamax()
  if sOptimizer=="Nadam":
    return OptimizerNadam()
  if sOptimizer=="Amsgrad":
    return OptimizerAmsgrad()
  if sOptimizer=="Adadelta" or sOptimizer=="AdaDelta":
    return OptimizerAdadelta()
  if sOptimizer=="AdaBelief":
    return OptimizerAdaBelief()
  if sOptimizer=="AdaBound":
    return OptimizerAdaBound()
  if sOptimizer=="RAdam":
    return OptimizerRAdam()
  if sOptimizer=="LAMB":
    return OptimizerLAMB()
  if sOptimizer=="Lion":
    return OptimizerLion()
  if sOptimizer=="Lookahead":
    return OptimizerLookahead()
  if sOptimizer=="Sophia":
    return OptimizerSophia()
  if sOptimizer=="FTRL":
    return OptimizerFTRL()

  return None
#######################################################################################