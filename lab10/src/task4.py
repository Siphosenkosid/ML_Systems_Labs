
import numpy as np

from locust import HttpUser, task, between


class FashionMNISTUser(HttpUser):

    wait_time = between(0.1, 0.5)

    def on_start(self):

        # Generate reproducible test images
        rng = np.random.default_rng(42)

        self.images = [
            rng.random((28, 28)).tolist()
            for _ in range(20)
        ]

        self.image_index = 0

    @task
    def predict_image(self):

        image = self.images[self.image_index]

        self.image_index = (
            self.image_index + 1
        ) % len(self.images)

        with self.client.post(
            "/predict",
            json={"image": image},
            name="/predict",
            catch_response=True
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP error: {response.status_code}"
                )
                return

            try:
                result = response.json()

                probabilities = result["probabilities"]

                if len(probabilities) != 10:
                    response.failure(
                        "Invalid number of probabilities"
                    )

                elif not np.isclose(
                    sum(probabilities), 1.0
                ):
                    response.failure(
                        "Invalid probability sum"
                    )

                else:
                    response.success()

            except (ValueError, KeyError):
                response.failure("Invalid API response")
