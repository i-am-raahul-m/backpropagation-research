import matplotlib.pyplot as plt
import numpy as np
import math

class Visual:
    @staticmethod
    def show_examples(images: np.ndarray, labels: np.ndarray):
        """
        Visualization function to show a plot of images with their truth labels.
        Plots a smallest square subplot possible

        Takes 2D numpy arrays `images` of shape(num_examples, 28, 28) or shape(num_examples, 28*28),
        `labels` of shape(num_examples,)
        """

        N = images.shape[0]
        assert N == labels.shape[0], "No. of feature vectors and truth labels must be equal."

        rows = cols = math.ceil(math.sqrt(N))
        index = 1

        plt.figure(figsize=(10, 10))
        plt.subplots_adjust(hspace=0.5)

        for image, label in zip(images, labels):   
            if len(image.shape) == 1:
                image = image.reshape(28, 28)
            
            plt.subplot(rows, cols, index)        
            plt.imshow(image, cmap=plt.cm.gray)
            plt.title(f"idx:{index} label:{label}", fontsize = 12)
            plt.axis("off")      
            index += 1

    @staticmethod
    def show_results(images: np.ndarray, preds: np.ndarray, labels: np.ndarray, side: int=4):
        """
        Visualization function to show a plot of images with comparison of predictions and truth labels.
        Plots multiple pages of square subplots with `side` no. of rows, per page
        
        Takes 2D numpy arrays `images` of shape(num_examples, 28, 28) or shape(num_examples, 28*28),
        `preds` of shape(num_examples,) and
        `labels` of shape(num_examples,)
        """

        N = len(images)
        if N != len(preds) or N != len(labels):
            raise ValueError("Provide one prediction and one label per image.")
        if side < 1:
            raise ValueError("side must be positive.")
        if N == 0:
            return

        page_size = side * side
        num_pages = (N + page_size - 1) // page_size
        page = 0

        fig, axes = plt.subplots(
            side, side, figsize=(2 * side, 2 * side), squeeze=False
        )
        fig.subplots_adjust(top=0.88, hspace=0.6)

        def draw_page():
            start = page * page_size

            for offset, ax in enumerate(axes.flat):
                ax.clear()
                ax.set_axis_off()

                i = start + offset
                if i >= N:
                    continue

                image = images[i]
                if image.ndim == 1:
                    image = image.reshape(28, 28)

                pred, label = preds[i], labels[i]
                color = "#d4edda" if pred == label else "#f8d7da"

                ax.imshow(image, cmap="gray")
                ax.set_title(
                    f"Pred {pred} | True {label}",
                    fontsize=10,
                    backgroundcolor=color,
                )

            fig.suptitle(f"Page {page + 1} of {num_pages}")
            fig.canvas.draw_idle()

        def on_scroll(event):
            nonlocal page
            if event.button == "down" and page < num_pages - 1:
                page += 1
            elif event.button == "up" and page > 0:
                page -= 1
            else:
                return
            draw_page()

        fig.canvas.mpl_connect("scroll_event", on_scroll)
        draw_page()
        plt.show()