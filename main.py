import numpy as np
import jax.numpy as jnp
import jax
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.dpi']=300 # highres display

from IPython.display import clear_output
from time import sleep

import imageio
import io

def BoltzmannStep(v,b,w,random_key):
    batchsize=jnp.shape(v)[0]
    hidden_dim=jnp.shape(w)[1]
    z=b+jnp.dot(v,w)
    P=1/(jnp.exp(-z)+1) # Aktivierungswahrscheinlichkeit

    random_key,new_key = jax.random.split(random_key)
    p=jax.random.uniform(new_key,shape=[batchsize,hidden_dim]) # Zufallszahlen zwischen 0 und 1
    return new_key, jnp.array(p<=P,dtype='int')

def BoltzmannSequence(v,a,b,w,random_key,drop_h_prime=False):

    '''
    Perform one sequence of steps v -> h -> v' -> h'
    '''
    random_key, h = BoltzmannStep(v,b,w,random_key)
    random_key, v_prime = BoltzmannStep(h,a,np.transpose(w),random_key)
    if not drop_h_prime:
        random_key, h_prime = BoltzmannStep(v_prime,b,w,random_key)
    else:
        h_prime = np.zeros(np.shape(h))
    return random_key,v,h,v_prime,h_prime

def trainStep(v,a,b,w,random_key):

    random_key,v,h,v_prime,h_prime=BoltzmannSequence(v,a,b,w,random_key)
    return( random_key,
            jnp.average(v,axis=0)-jnp.average(v_prime,axis=0) ,
            jnp.average(h,axis=0)-jnp.average(h_prime,axis=0) ,
            jnp.average(v[:,:,None]*h[:,None,:],axis=0)-
               jnp.average(v_prime[:,:,None]*h_prime[:,None,:],axis=0) )

def produce_samples_rectangles(batchsize, width, height, random_key):
    num_visible = width * height

    x_coords = jnp.arange(width)
    y_coords = jnp.arange(height)

    random_key, center_x_key, center_y_key, size_w_key, size_h_key = jax.random.split(random_key, 5)
    
    center_x = jax.random.uniform(center_x_key, shape=(batchsize, 1, 1)) * width
    center_y = jax.random.uniform(center_y_key, shape=(batchsize, 1, 1)) * height

    rect_width = (jax.random.uniform(size_w_key, shape=(batchsize, 1, 1)) * (width / 2 - 1)) + 1
    rect_height = (jax.random.uniform(size_h_key, shape=(batchsize, 1, 1)) * (height / 2 - 1)) + 1

    mask_x = jnp.abs(x_coords[None, None, :] - center_x) < rect_width / 2
    mask_y = jnp.abs(y_coords[None, :, None] - center_y) < rect_height / 2

    images_2d = (mask_x & mask_y).astype('int') # 2D Bilder mit Rechtecken

    images_1d = jnp.reshape(images_2d, (batchsize, num_visible)) # 1D Bilder
    
    return random_key, images_1d, images_2d

def generate_new_images(batchsize, generation_steps, a, b, w, random_key, num_visible):

    random_key, v_key = jax.random.split(random_key)
    v = jax.random.randint(v_key, shape=(batchsize, num_visible), minval=0, maxval=2)

    for j in range(generation_steps):

        random_key, _, _, v_prime, _ = BoltzmannSequence(v, a, b, w, random_key, drop_h_prime=True)
        v = v_prime

    return v

def plot_generated_images(width, height, batchsize, generation_steps, a, b, w, random_key, num_visible):
    fig, axes = plt.subplots(5, 10, figsize=(20, 10))
    v = generate_new_images(batchsize, generation_steps, a, b, w, random_key, num_visible)
    for i, ax in enumerate(axes.flat):
        if i < batchsize:
            img_2d = jnp.reshape(v[i], (height, width)) # 2D-Bilder (sollen Rechtecke zeigen)
            ax.imshow(img_2d, interpolation='nearest')
        ax.axis('off')

    plt.tight_layout()
    plt.show()

def training_network(width, height, num_hidden, batchsize, eta, nsteps):
    num_visible = width * height
    skipsteps=10

    random_key = jax.random.key(42) # first 'key', like setting a random seed

    random_key,new_key = jax.random.split(random_key)
    a=jax.random.uniform(new_key,shape=(num_visible,))

    random_key,new_key = jax.random.split(random_key)
    b=jax.random.uniform(new_key,shape=(num_hidden,))

    random_key,new_key = jax.random.split(random_key)
    w=jax.random.uniform(new_key,shape=(num_visible,num_hidden))

    test_samples=jnp.zeros([num_visible,nsteps])

    for j in range(nsteps):
        random_key, v1d, v2d = produce_samples_rectangles(batchsize, width, height, random_key)
        random_key,da,db,dw=trainStep(v1d,a,b,w,random_key)
        a+=eta*da
        b+=eta*db
        w+=eta*dw
        test_samples=test_samples.at[:,j].set(v1d[0,:])

    return a,b,w,test_samples, random_key