import { useState, useEffect } from 'react';
import './ShowImage.css'; // Importing CSS for styling

const ShowImage = ({ images }) => {
    const [currentIndex, setCurrentIndex] = useState(0);
    const [isPlaying, setIsPlaying] = useState(true);

    useEffect(() => {
        setCurrentIndex(0);
    }, [images]);

    // Auto-advance slides every 5 seconds
    useEffect(() => {
        let timer;
        if (isPlaying && images.length > 1) {
            timer = setInterval(() => {
                setCurrentIndex((prevIndex) => 
                    prevIndex === images.length - 1 ? 0 : prevIndex + 1
                );
            }, 5000);
        }
        return () => clearInterval(timer);
    }, [images.length, isPlaying]);

    const goToPrevious = () => {
        setCurrentIndex((prevIndex) => 
            prevIndex === 0 ? images.length - 1 : prevIndex - 1
        );
    };

    const goToNext = () => {
        setCurrentIndex((prevIndex) => 
            prevIndex === images.length - 1 ? 0 : prevIndex + 1
        );
    };

    const togglePlayPause = () => {
        setIsPlaying(!isPlaying);
    };

    // No placeholder: the panel around it says what will appear.
    if (!images.length) return null;

    const selectedIndex = currentIndex < images.length ? currentIndex : 0;
    const selectedImage = images[selectedIndex];

    return (
        <div className="image-container">
            <div className="slideshow-container">
                {images.length > 1 && (
                    <button className="nav-button prev" onClick={goToPrevious}>
                        &#10094;
                    </button>
                )}
                <div className="img-populator">
                    <img 
                        src={selectedImage.src}
                        alt={selectedImage.caption}
                    />
                </div>
                {images.length > 1 && (
                    <button className="nav-button next" onClick={goToNext}>
                        &#10095;
                    </button>
                )}
                <div className="caption-container">
                    <h5 className="image-caption">{selectedImage.caption}</h5>
                </div>
                <div className="dots-container">
                    {images.map((_, index) => (
                        <span 
                            key={index}
                            className={`dot ${index === selectedIndex ? 'active' : ''}`}
                            onClick={() => setCurrentIndex(index)}
                        />
                    ))}
                </div>
                {images.length > 1 && (
                    <button className="play-pause-button" onClick={togglePlayPause}>
                        {isPlaying ? '⏸' : '▶'}
                    </button>
                )}
            </div>
        </div>
    );
};

export default ShowImage;
