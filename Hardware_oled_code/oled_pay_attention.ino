#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// Display config
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET    -1
#define SCREEN_ADDRESS 0x3C

#define I2C_SDA 21
#define I2C_SCL 22

// Buzzer config
#define BUZZER_PIN 25
#define BUZZER_TYPE_ACTIVE  false  
#define BUZZER_FREQ 2000             
#define BUZZER_CHANNEL 0             

// Beep pattern
const unsigned long BEEP_ON_MS  = 200;   // beep duration
const unsigned long BEEP_OFF_MS = 1800; 
unsigned long lastBeepChange = 0;
bool beepIsOn = false;

// Attention mode flag — buzzer only sounds when this is true
bool attentionActive = true;

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// ---------- Buzzer helpers ----------
void buzzerSetup() {
  if (BUZZER_TYPE_ACTIVE) {
    pinMode(BUZZER_PIN, OUTPUT);
    digitalWrite(BUZZER_PIN, LOW);
  } else {
    ledcSetup(BUZZER_CHANNEL, BUZZER_FREQ, 8);
    ledcAttachPin(BUZZER_PIN, BUZZER_CHANNEL);
    ledcWrite(BUZZER_CHANNEL, 0);  // off
  }
}

void buzzerOn() {
  if (BUZZER_TYPE_ACTIVE) {
    digitalWrite(BUZZER_PIN, HIGH);
  } else {
    ledcWriteTone(BUZZER_CHANNEL, BUZZER_FREQ);
  }
}

void buzzerOff() {
  if (BUZZER_TYPE_ACTIVE) {
    digitalWrite(BUZZER_PIN, LOW);
  } else {
    ledcWriteTone(BUZZER_CHANNEL, 0);
  }
}

void updateBuzzer() {
  if (!attentionActive) {
    if (beepIsOn) { buzzerOff(); beepIsOn = false; }
    return;
  }

  unsigned long now = millis();
  if (beepIsOn && now - lastBeepChange >= BEEP_ON_MS) {
    buzzerOff();
    beepIsOn = false;
    lastBeepChange = now;
  } else if (!beepIsOn && now - lastBeepChange >= BEEP_OFF_MS) {
    buzzerOn();
    beepIsOn = true;
    lastBeepChange = now;
  }
}

// ---------- Sad face ----------
const int FACE_CX = 64;
const int FACE_CY = 38;
const int FACE_R  = 18;
int blinkTimer = 0;
bool blinking = false;

void drawSadFace(bool blink) {
  display.drawCircle(FACE_CX, FACE_CY, FACE_R, SSD1306_WHITE);
  display.drawLine(FACE_CX - 11, FACE_CY - 10, FACE_CX - 4, FACE_CY - 7, SSD1306_WHITE);
  display.drawLine(FACE_CX + 4,  FACE_CY - 7,  FACE_CX + 11, FACE_CY - 10, SSD1306_WHITE);

  if (blink) {
    display.drawLine(FACE_CX - 8, FACE_CY - 3, FACE_CX - 4, FACE_CY - 3, SSD1306_WHITE);
    display.drawLine(FACE_CX + 4, FACE_CY - 3, FACE_CX + 8, FACE_CY - 3, SSD1306_WHITE);
  } else {
    display.fillCircle(FACE_CX - 6, FACE_CY - 3, 2, SSD1306_WHITE);
    display.fillCircle(FACE_CX + 6, FACE_CY - 3, 2, SSD1306_WHITE);
  }

  display.fillTriangle(
    FACE_CX - 8, FACE_CY + 1,
    FACE_CX - 10, FACE_CY + 6,
    FACE_CX - 6,  FACE_CY + 6,
    SSD1306_WHITE
  );
  display.fillCircle(FACE_CX - 8, FACE_CY + 7, 2, SSD1306_WHITE);

  for (int dx = -7; dx <= 7; dx++) {
    int dy = (dx * dx) / 10;
    display.drawPixel(FACE_CX + dx, FACE_CY + 10 - dy, SSD1306_WHITE);
  }
}

// ---------- Sparkles ----------
const int NUM_SPARKLES = 10;
struct Sparkle { int x, y, age, maxAge; bool active; };
Sparkle sparkles[NUM_SPARKLES];

void spawnSparkle(Sparkle &s);
void drawSparkle(Sparkle &s);

bool insideFaceGuard(int x, int y) {
  int dx = x - FACE_CX;
  int dy = y - FACE_CY;
  return (dx * dx + dy * dy) < (FACE_R + 4) * (FACE_R + 4);
}

void spawnSparkle(Sparkle &s) {
  int tries = 0;
  do {
    s.x = random(2, SCREEN_WIDTH - 2);
    s.y = random(18, SCREEN_HEIGHT - 2);
    tries++;
  } while (insideFaceGuard(s.x, s.y) && tries < 10);

  s.age = 0;
  s.maxAge = random(6, 14);
  s.active = true;
}

void drawSparkle(Sparkle &s) {
  if (!s.active) return;
  int phase = s.age % 4;
  if (phase == 0) {
    display.drawPixel(s.x, s.y, SSD1306_WHITE);
  } else if (phase == 1) {
    display.drawPixel(s.x, s.y, SSD1306_WHITE);
    display.drawPixel(s.x - 1, s.y, SSD1306_WHITE);
    display.drawPixel(s.x + 1, s.y, SSD1306_WHITE);
    display.drawPixel(s.x, s.y - 1, SSD1306_WHITE);
    display.drawPixel(s.x, s.y + 1, SSD1306_WHITE);
  } else if (phase == 2) {
    display.drawPixel(s.x - 1, s.y - 1, SSD1306_WHITE);
    display.drawPixel(s.x + 1, s.y - 1, SSD1306_WHITE);
    display.drawPixel(s.x - 1, s.y + 1, SSD1306_WHITE);
    display.drawPixel(s.x + 1, s.y + 1, SSD1306_WHITE);
  } else {
    display.drawPixel(s.x, s.y, SSD1306_WHITE);
  }
}

// ---------- Setup & Loop ----------
void setup() {
  Serial.begin(115200);
  Wire.begin(I2C_SDA, I2C_SCL);

  buzzerSetup();

  if (!display.begin(SSD1306_SWITCHCAPVCC, SCREEN_ADDRESS)) {
    Serial.println("SSD1306 not found! Check wiring/address.");
    while (true) delay(1000);
  }

  Serial.println("OLED initialized. Attention mode ACTIVE.");
  randomSeed(esp_random());

  for (int i = 0; i < NUM_SPARKLES; i++) sparkles[i].active = false;

  display.clearDisplay();
  display.display();
}

void loop() {
  // Optional: receive serial commands to toggle attention mode
  // Send '0' to activate, '1' to deactivate (silence buzzer + clear screen)
  if (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '0') {
      attentionActive = true;
      Serial.println("Attention mode: ACTIVE");
    } else if (c == '1') {
      attentionActive = false;
      Serial.println("Attention mode: OFF");
    }
  }

  if (attentionActive) {
    display.clearDisplay();

    display.setTextColor(SSD1306_WHITE);
    display.setTextSize(1);
    display.setCursor(25, 4);
    display.println("Pay attention!");

    for (int i = 0; i < NUM_SPARKLES; i++) {
      if (!sparkles[i].active && random(6) == 0) spawnSparkle(sparkles[i]);
      if (sparkles[i].active) {
        drawSparkle(sparkles[i]);
        sparkles[i].age++;
        if (sparkles[i].age >= sparkles[i].maxAge) sparkles[i].active = false;
      }
    }

    drawSadFace(blinking);

    blinkTimer++;
    if (!blinking && blinkTimer > 60) { blinking = true; blinkTimer = 0; }
    else if (blinking && blinkTimer > 4) { blinking = false; blinkTimer = 0; }

    display.display();
  } else {
    // Idle: blank screen, no sound
    display.clearDisplay();
    display.display();
  }

  updateBuzzer();
  delay(80);
}