// src/data_loader.h
#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#include <string>
#include <tensorflow/core/framework/tensor.h>

namespace tf_mnist {

tensorflow::Tensor load_mnist_images(const std::string& filename, int num_images = 60000);
tensorflow::Tensor load_mnist_labels(const std::string& filename, int num_labels = 60000);

} // namespace tf_mnist

#endif // DATA_LOADER_H