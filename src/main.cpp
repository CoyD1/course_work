#include <iostream>
#include <filesystem>
#include <tensorflow/cc/saved_model/loader.h>
#include <tensorflow/cc/saved_model/tag_constants.h>
#include "data_loader.h"

using namespace tensorflow;
namespace fs = std::filesystem;

int main() {
    try {
        // Путь к корню проекта
        fs::path project_root = fs::current_path().parent_path();
        // Папка с данными
        fs::path data_dir = project_root / "data";
        // Папка с моделью
        fs::path model_dir = project_root / "models" / "mnist_model";

        // Загружаем тестовые данные (первые 100 изображений)
        Tensor test_images = tf_mnist::load_mnist_images((data_dir / "test_images.bin").string(), 100);
        // Загружаем метки (ответы)
        Tensor test_labels = tf_mnist::load_mnist_labels((data_dir / "test_labels.bin").string(), 100);

        // Настройки сессии
        SessionOptions session_options;
        RunOptions run_options;

        // Объект, который хранит загруженную модель
        SavedModelBundle bundle;
        // Загрузка модели
        Status status = LoadSavedModel(
            session_options, // Настройка сессии
            run_options, // настройка запуска
            model_dir.string(), // путь к папке модели
            {kSavedModelTagServe}, // тег для модели, готовой к использованию
            &bundle // тензерфлоу сюда запишет загруженную модель
        );
        // если загрузка не удалась выходим с ошибкой
        if (!status.ok()) {
            throw std::runtime_error("Ошибка загрузки модели: " + status.ToString());
        }
        // счётчик правильных ответов
        int correct = 0;
        // кольчество изображений
        const int num_samples = test_images.dim_size(0);

        std::cout << "Тестируем " << num_samples << " изображений...\n";

        for (int i = 0; i < num_samples; ++i) {
            // Подготовка одного изображения
            
            //Тензор для одного изображения
            // [1, 28, 28] - 1 картинка 28 * 28
            // DT_FLOAT - модель ожидает числа с плавающей запятой
            Tensor input_tensor(DT_FLOAT, TensorShape({1, 28, 28}));

            // доступ к данным как к одномерному массиву
            auto input_flat = input_tensor.flat<float>();

            // доступ к исходным данным
            auto img_flat = test_images.tensor<uint8_t, 4>();

            // переносим пиксели с исходного изображения в input_tensor
            for (int j = 0; j < 28 * 28; ++j) {
                // делим на 255 чтобы перевести в диапазон от 0 до 1
                input_flat(j) = static_cast<float>(img_flat(i, j / 28, j % 28, 0)) / 255.0f;
            }

            // Запуск нейросети

            // Вектор хранения результата
            std::vector<Tensor> outputs;

            // Запуск модели
            // на вход {"serving_default_keras_tensor:0", input_tensor}
            // запрашивает выход {"StatefulPartitionedCall_1:0"}
            status = bundle.session->Run(
                {{"serving_default_keras_tensor:0", input_tensor}},
                {"StatefulPartitionedCall_1:0"}, 
                {},
                &outputs
            );
            // Пропуск изображения в случае ошибки
            if (!status.ok()) {
                std::cerr << "Ошибка на изображении " << i << ": " << status.ToString() << "\n";
                continue;
            }

            // Анализ результатов
            
            // Результат - массив из 10 чисел (вероятности для цифр)
            auto result = outputs[0].flat<float>();

            // находим цифру с максимальной вероятностью
            int predicted = 0;
            float max_val = result(0); // пусть будет 0
            // проверка остальных цифр
            for (int k = 1; k < 10; ++k) {
                if (result(k) > max_val) {
                    max_val = result(k);
                    predicted = k;
                }
            }

            // получаем правильный ответ из тестовых меток
            int actual = static_cast<int>(test_labels.flat<uint8_t>()(i));

            // Угадала ли модель
            if (predicted == actual) {
                correct++;
            }

            // Выводим первые 5
            if (i < 10) {
                std::cout << "Изображение " << i << ": предсказано=" << predicted
                          << ", реальное=" << actual << "\n";
            }
        }

        // Вывод общей точности
        float accuracy = static_cast<float>(correct) / num_samples * 100.0f;
        std::cout << "\n=== Результат ===\n";
        std::cout << "Правильно предсказано: " << correct << " из " << num_samples << "\n";
        std::cout << "Точность: " << accuracy << "%\n";

    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}