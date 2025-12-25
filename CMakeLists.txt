cmake_minimum_required(VERSION 3.15)
project(tf_mnist_cpp)

# Укажите путь к вашей сборке TensorFlow
set(TF_ROOT /home/cody/projects/tensorflow)

# === ЗАГОЛОВКИ ===
include_directories(${TF_ROOT}/bazel-bin/tensorflow/include)
include_directories(${TF_ROOT}/bazel-tensorflow/external/com_google_protobuf/src)
include_directories(${TF_ROOT}/bazel-tensorflow/external/com_google_absl)
include_directories(${TF_ROOT}/bazel-tensorflow/external/eigen_archive)
include_directories(${TF_ROOT}/bazel-tensorflow/external/nsync/public)
include_directories(${TF_ROOT}/bazel-tensorflow/external/com_github_grpc_grpc/include)
include_directories(${TF_ROOT}/bazel-tensorflow/external/com_github_google_flatbuffers/include)

# === БИБЛИОТЕКИ ===
link_directories(${TF_ROOT}/bazel-bin/tensorflow)

# === ИСХОДНИКИ ДЛЯ ПЕРВОГО ИСПОЛНЯЕМОГО ФАЙЛА (загрузка данных) ===
add_executable(tf_mnist_cpp
    src/main.cpp
    src/data_loader.cpp
)

# === ИСХОДНИКИ ДЛЯ ВТОРОГО ИСПОЛНЯЕМОГО ФАЙЛА (обучение на C++) ===

# === ОБЩИЕ ЗАВИСИМОСТИ ===
set(COMMON_LIBS
    tensorflow_cc
    tensorflow_framework
    protobuf
    absl_status
    absl_strings
    absl_base
    absl_malloc_internal
    ${TF_ROOT}/bazel-bin/external/nsync/libnsync.a
    stdc++fs
    dl pthread rt
)

# === ЛИНКОВКА ===
target_link_libraries(tf_mnist_cpp ${COMMON_LIBS})

# === СТАНДАРТ C++ ===
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)