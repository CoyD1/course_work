#include "data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <filesystem>

namespace tf_mnist {

// Функция чтения всего бинарного файла
std::vector<uint8_t> read_binary_file(const std::string& filename, size_t expected_size) {
    std::ifstream file(filename, std::ios::binary);
    // Если файл не открылся
    if (!file.is_open()) {
        throw std::runtime_error("Не удалось открыть файл: " + filename);
    }
    
    // Создание пустого вектора нужного размера 
    std::vector<uint8_t> data(expected_size);
    file.read(reinterpret_cast<char*>(data.data()), expected_size);
    
    // Проверка сколько байт прочитано
    if (file.gcount() != static_cast<ptrdiff_t>(expected_size)) {
        throw std::runtime_error("Размер файла не соответствует ожидаемому");
    }
    file.close();
    return data;
}

// Загружает изображения MNIST и возвращает как tensor
tensorflow::Tensor load_mnist_images(const std::string& filename, int num_images) {
    // Размер изображения 28*28
    const int image_size = 28 * 28;
    // Всего сколько байт нужно прочитать
    const size_t total_bytes = num_images * image_size;

    // Чтение файла как байты
    auto raw_data = read_binary_file(filename, total_bytes);

    // Создание тензора, DT_IUNT8 - числа от 0 до 255
    // Форма [num_images, 28, 28, 1]
    tensorflow::Tensor images(tensorflow::DT_UINT8, tensorflow::TensorShape({num_images, 28, 28, 1}));

    // Плоское представление тензора, чтобы скопировать данные блоком, а не по одному пикселю
    auto flat = images.flat<uint8_t>();

    // Копируем все прочитанные байты в память тензора
    std::memcpy(flat.data(), raw_data.data(), total_bytes); 
    

    return images;
}
// Загружает метки MNIST как тензор
tensorflow::Tensor load_mnist_labels(const std::string& filename, int num_labels) {
    const size_t total_bytes = num_labels; 

    // Читаем файл как сырые байты
    auto raw_data = read_binary_file(filename, total_bytes);

    // Тензор для меток, DT_UINT8 - (метки - целые числа от 0 до 9)
    tensorflow::Tensor labels(tensorflow::DT_UINT8, tensorflow::TensorShape({num_labels}));
    
    // Плоское представление
    auto flat = labels.flat<uint8_t>();
    // Копирование данных
    std::memcpy(flat.data(), raw_data.data(), total_bytes);

    return labels; // Возвращение тензора с метками
}

} // namespace tf_mnist